// tests/kernels/moe_q8_0_test.cpp - parity and microbench for prefill::q8_moe on Blackwell SM121.
#include "basalt/prefill/moe_q8_0.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace q8m = basalt::prefill::q8_moe;

namespace {

float rng_val(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t v = (int32_t) ((s >> 32) & 0xFFFFu) - 32768;
    return (float) v / 16384.0f;
}

void make_q8_0_matrix(const std::vector<float>& src, int rows, int cols, std::vector<uint8_t>& out, std::vector<float>& deq) {
    const int nb = cols / 32;
    out.resize((size_t) rows * (size_t) nb * 34u);
    deq.resize((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* p = &src[(size_t) r * cols + b * 32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const uint16_t d16 = __half_as_ushort(__float2half(amax / 127.0f));
            const float d = __half2float(__ushort_as_half(d16));
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* dst = &out[((size_t) r * nb + b) * 34u];
            std::copy_n(reinterpret_cast<const uint8_t*>(&d16), 2, dst);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(p[i] * inv);
                q = std::max(-127, std::min(127, q));
                dst[2 + i] = (uint8_t) (int8_t) q;
                deq[(size_t) r * cols + b * 32 + i] = (float) (int8_t) q * d;
            }
        }
    }
}

void quantize_act_ref(const std::vector<float>& x, int rows, int cols, std::vector<float>& x_q) {
    x_q.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            const float* p = &x[(size_t) r * cols + b * 32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax / 127.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(p[i] * inv);
                q = std::max(-127, std::min(127, q));
                x_q[(size_t) r * cols + b * 32 + i] = (float) q * d;
            }
        }
    }
}

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

bool check_parity(int n, const std::vector<int>& counts, int N, int FF) {
    const int pairs = [&] { int s = 0; for (int c : counts) s += c; return s; }();
    const int rows = std::max(32, pairs / 2 + 5);
    uint64_t seed = 1337ULL + (uint64_t) N * 31 + (uint64_t) FF;

    std::vector<float> hx((size_t) rows * N);
    for (float& v : hx) v = rng_val(seed);

    const size_t gu_bytes = (size_t) (2 * FF) * (size_t) (N / 32) * 34u;
    const size_t dn_bytes = (size_t) N * (size_t) (FF / 32) * 34u;
    const size_t stride = gu_bytes + dn_bytes;

    std::vector<uint8_t> hw((size_t) n * stride);
    std::vector<std::vector<float>> ref_g(n), ref_u(n), ref_d(n);
    for (int e = 0; e < n; ++e) {
        std::vector<float> fg((size_t) FF * N), fu((size_t) FF * N), fd((size_t) N * FF);
        for (float& v : fg) v = rng_val(seed) * 0.25f;
        for (float& v : fu) v = rng_val(seed) * 0.25f;
        for (float& v : fd) v = rng_val(seed) * 0.25f;
        std::vector<uint8_t> qg, qu, qd;
        make_q8_0_matrix(fg, FF, N, qg, ref_g[e]);
        make_q8_0_matrix(fu, FF, N, qu, ref_u[e]);
        make_q8_0_matrix(fd, N, FF, qd, ref_d[e]);
        uint8_t* dst = &hw[(size_t) e * stride];
        std::copy(qg.begin(), qg.end(), dst);
        std::copy(qu.begin(), qu.end(), dst + qg.size());
        std::copy(qd.begin(), qd.end(), dst + gu_bytes);
    }

    std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
    hb[0] = 0;
    for (int e = 0; e < n; ++e) hb[e + 1] = hb[e] + counts[e];
    for (int i = 0; i < pairs; ++i) {
        hids[i] = (i * 17 + 3) % rows;
        hdst[i] = pairs - 1 - i;   // reversed scatter test
    }

    // Reference CPU computation (matches exact Q8_0 act/weight quantization)
    std::vector<float> x_q;
    quantize_act_ref(hx, rows, N, x_q);
    std::vector<float> ref_h((size_t) pairs * FF);
    for (int e = 0; e < n; ++e) {
        for (int r = hb[e]; r < hb[e + 1]; ++r) {
            const float* xr = &x_q[(size_t) hids[r] * N];
            for (int f = 0; f < FF; ++f) {
                double sg = 0.0, su = 0.0;
                const float* wg = &ref_g[e][(size_t) f * N];
                const float* wu = &ref_u[e][(size_t) f * N];
                for (int k = 0; k < N; ++k) {
                    sg += (double) xr[k] * (double) wg[k];
                    su += (double) xr[k] * (double) wu[k];
                }
                ref_h[(size_t) r * FF + f] = silu_f((float) sg) * (float) su;
            }
        }
    }
    std::vector<float> h_q;
    quantize_act_ref(ref_h, pairs, FF, h_q);
    std::vector<float> ref_out((size_t) pairs * N, 0.0f);
    for (int e = 0; e < n; ++e) {
        for (int r = hb[e]; r < hb[e + 1]; ++r) {
            const float* hr = &h_q[(size_t) r * FF];
            float* out_r = &ref_out[(size_t) hdst[r] * N];
            for (int c = 0; c < N; ++c) {
                double sd = 0.0;
                const float* wd = &ref_d[e][(size_t) c * FF];
                for (int k = 0; k < FF; ++k) sd += (double) hr[k] * (double) wd[k];
                out_r[c] = (float) sd;
            }
        }
    }

    // GPU execution using BlobTable (mix of even & odd mod-16 pointers since stride % 16 == 8 for odd N/FF/...)
    float *dx, *dh, *dout;
    uint8_t* dw;
    void *da_x, *da_h;
    int32_t *db, *dblk, *dids, *ddst;
    unsigned long long* dblobs;
    cudaMalloc(&dx, (size_t) rows * N * 4);
    cudaMalloc(&dh, (size_t) pairs * FF * 4);
    cudaMalloc(&dout, (size_t) pairs * N * 4);
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&da_x, q8m::act_bytes(rows, N));
    cudaMalloc(&da_h, q8m::act_bytes(pairs, FF));
    cudaMalloc(&db, (size_t) (n + 1) * 4);
    cudaMalloc(&dblk, (size_t) (n + 1) * 4);
    cudaMalloc(&dids, (size_t) pairs * 4);
    cudaMalloc(&ddst, (size_t) pairs * 4);
    cudaMalloc(&dblobs, (size_t) n * 8);
    cudaMemcpy(dx, hx.data(), (size_t) rows * N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), (size_t) (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddst, hdst.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice);

    q8m::BlobTable tbl;
    tbl.n = n;
    for (int e = 0; e < n; ++e) tbl.blob[e] = dw + (size_t) e * stride;
    q8m::write_table(tbl, dblobs, nullptr);
    q8m::plan_blocks(db, n, dblk, nullptr);
    const int64_t blocks = q8m::max_blocks(pairs, n);

    q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr);
    q8m::Product gu{};
    gu.blobs = dblobs; gu.w_rows = 2 * FF; gu.w_cols = N; gu.n = n;
    gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = blocks;
    gu.ids = dids; gu.dst = dh; gu.ld_dst = FF; gu.swiglu = true;
    q8m::run(gu, nullptr);

    q8m::quantize_range(dh, FF, FF, da_h, pairs, db, db + n, pairs, nullptr);
    q8m::Product dn{};
    dn.blobs = dblobs; dn.w_off = gu_bytes; dn.w_rows = N; dn.w_cols = FF; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = blocks;
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = N; dn.swiglu = false;
    q8m::run(dn, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_h((size_t) pairs * FF), got_out((size_t) pairs * N);
    cudaMemcpy(got_h.data(), dh, got_h.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost);

    double err2_h = 0, ref2_h = 0, err2_o = 0, ref2_o = 0;
    for (size_t i = 0; i < ref_h.size(); ++i) {
        double d = (double) got_h[i] - (double) ref_h[i];
        err2_h += d * d; ref2_h += (double) ref_h[i] * (double) ref_h[i];
    }
    for (size_t i = 0; i < ref_out.size(); ++i) {
        double d = (double) got_out[i] - (double) ref_out[i];
        err2_o += d * d; ref2_o += (double) ref_out[i] * (double) ref_out[i];
    }
    const double rel_h = std::sqrt(err2_h / std::max(ref2_h, 1e-12));
    const double rel_o = std::sqrt(err2_o / std::max(ref2_o, 1e-12));
    std::printf("parity [n=%d N=%d FF=%d pairs=%d]: h_rel=%.3e out_rel=%.3e\n", n, N, FF, pairs, rel_h, rel_o);

    // Check fused dst_q8 + BF16 down (128x128 and 64x64)
    auto check_fused = [&](bool down64) {
        void* da_hf = nullptr;
        uint16_t* dout16 = nullptr;
        cudaMalloc(&da_hf, q8m::act_bytes(pairs, FF));
        cudaMalloc(&dout16, (size_t) pairs * N * 2);
        cudaMemset(dout16, 0, (size_t) pairs * N * 2);

        q8m::Product guf{};
        guf.blobs = dblobs; guf.w_rows = 2 * FF; guf.w_cols = N; guf.n = n;
        guf.act = da_x; guf.act_rows = rows; guf.bounds = db; guf.blk_off = dblk; guf.blocks = blocks;
        guf.ids = dids; guf.dst_q8 = da_hf; guf.dst_q8_rows = pairs; guf.ld_dst = FF; guf.swiglu = true;
        q8m::run(guf, nullptr);

        q8m::Product dnf{};
        dnf.blobs = dblobs; dnf.w_off = gu_bytes; dnf.w_rows = N; dnf.w_cols = FF; dnf.n = n;
        dnf.act = da_hf; dnf.act_rows = pairs; dnf.bounds = db; dnf.blk_off = dblk; dnf.blocks = blocks;
        dnf.dst_ids = ddst; dnf.dst_bf16 = dout16; dnf.down64 = down64; dnf.ld_dst = N; dnf.swiglu = false;
        q8m::run(dnf, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> got16((size_t) pairs * N);
        cudaMemcpy(got16.data(), dout16, got16.size() * 2, cudaMemcpyDeviceToHost);
        double e2 = 0, r2 = 0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            const float gf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&got16[i]));
            const double d = (double) gf - (double) ref_out[i];
            e2 += d * d; r2 += (double) ref_out[i] * (double) ref_out[i];
        }
        const double rel16 = std::sqrt(e2 / std::max(r2, 1e-12));
        std::printf("  fused+bf16 (%s) [n=%d N=%d FF=%d]: out_rel=%.3e\n",
                    down64 ? "64x64" : "128x128", n, N, FF, rel16);
        cudaFree(da_hf); cudaFree(dout16);
        return rel16 < 5e-3;
    };
    const bool ok_fused = check_fused(false) && check_fused(true);

    cudaFree(dx); cudaFree(dh); cudaFree(dout); cudaFree(dw);
    cudaFree(da_x); cudaFree(da_h); cudaFree(db); cudaFree(dblk);
    cudaFree(dids); cudaFree(ddst); cudaFree(dblobs);
    return rel_h < 5e-4 && rel_o < 5e-4 && ok_fused;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;

    bool ok = true;
    ok &= check_parity(6, {1, 7, 63, 128, 135, 257}, 384, 256);   // odd nkt=3 + pad8 + multi-tile
    ok &= check_parity(4, {5, 0, 129, 64}, 2048, 512);            // Qwen4-35B-A3B exact widths + empty expert
    if (!ok) {
        std::fprintf(stderr, "FAIL: moe_q8_0 parity check\n");
        return 1;
    }

    // Microbench at Qwen4-35B-A3B prefill chunk scale (T=16384, K=8, n=128 experts slice, N=2048, FF=512)
    constexpr int64_t rows = 16384, pairs = 16384 * 8 / 2;   // 128/256 experts ~ 65536 pairs
    constexpr int n = 128, N = 2048, FF = 512;
    const size_t gu_bytes = (size_t) (2 * FF) * (size_t) (N / 32) * 34u;
    const size_t dn_bytes = (size_t) N * (size_t) (FF / 32) * 34u;
    const size_t stride = gu_bytes + dn_bytes;

    float *dx, *dh, *dout;
    uint8_t* dw;
    void *da_x, *da_h;
    int32_t *db, *dblk, *dids, *ddst;
    cudaMalloc(&dx, rows * N * 4); cudaMemset(dx, 0, rows * N * 4);
    cudaMalloc(&dh, pairs * FF * 4);
    cudaMalloc(&dout, pairs * N * 4);
    cudaMalloc(&dw, (size_t) n * stride); cudaMemset(dw, 0, (size_t) n * stride);
    cudaMalloc(&da_x, q8m::act_bytes(rows, N));
    cudaMalloc(&da_h, q8m::act_bytes(pairs, FF));
    cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMalloc(&dids, pairs * 4); cudaMalloc(&ddst, pairs * 4);
    std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = j * (int) (pairs / n);
    for (int64_t i = 0; i < pairs; ++i) { hids[i] = (int32_t) (i % rows); hdst[i] = (int32_t) i; }
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice);
    q8m::plan_blocks(db, n, dblk, nullptr);

    q8m::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_rows = 2 * FF; gu.w_cols = N; gu.n = n;
    gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = q8m::max_blocks(pairs, n);
    gu.ids = dids; gu.dst = dh; gu.ld_dst = FF; gu.swiglu = true;

    q8m::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = N; dn.w_cols = FF; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = q8m::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = N; dn.swiglu = false;

    q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr);
    q8m::run(gu, nullptr);
    q8m::quantize_range(dh, FF, FF, da_h, pairs, db, db + n, pairs, nullptr);
    q8m::run(dn, nullptr);
    cudaDeviceSynchronize();

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto meas = [&](const char* label, double ops, auto fn) {
        cudaEventRecord(a);
        for (int i = 0; i < 10; ++i) fn();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 10.0f;
        std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
    };
    uint16_t* dout16 = nullptr;
    cudaMalloc(&dout16, (size_t) pairs * N * 2);
    q8m::Product gu_q8 = gu;
    gu_q8.dst = nullptr; gu_q8.dst_q8 = da_h; gu_q8.dst_q8_rows = pairs;
    q8m::Product dn128 = dn;
    dn128.dst = nullptr; dn128.dst_bf16 = dout16; dn128.down64 = false;
    q8m::Product dn64 = dn128;
    dn64.down64 = true;

    meas("quant_x", 0.0, [&]{ q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr); });
    meas("gu+swiglu", 2.0 * pairs * (2 * FF) * N, [&]{ q8m::run(gu, nullptr); });
    meas("gu+swi+q8", 2.0 * pairs * (2 * FF) * N, [&]{ q8m::run(gu_q8, nullptr); });
    meas("quant_h", 0.0, [&]{ q8m::quantize_range(dh, FF, FF, da_h, pairs, db, db + n, pairs, nullptr); });
    meas("down_f32", 2.0 * pairs * N * FF, [&]{ q8m::run(dn, nullptr); });
    meas("down_bf16_128", 2.0 * pairs * N * FF, [&]{ q8m::run(dn128, nullptr); });
    meas("down_bf16_64", 2.0 * pairs * N * FF, [&]{ q8m::run(dn64, nullptr); });
    meas("half_v1", 2.0 * pairs * (3 * FF) * N, [&]{
        q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr);
        q8m::run(gu, nullptr);
        q8m::quantize_range(dh, FF, FF, da_h, pairs, db, db + n, pairs, nullptr);
        q8m::run(dn, nullptr);
    });
    meas("half_v2_128", 2.0 * pairs * (3 * FF) * N, [&]{
        q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr);
        q8m::run(gu_q8, nullptr);
        q8m::run(dn128, nullptr);
    });
    meas("half_v2_64", 2.0 * pairs * (3 * FF) * N, [&]{
        q8m::quantize_tokens(dx, rows, N, N, da_x, nullptr);
        q8m::run(gu_q8, nullptr);
        q8m::run(dn64, nullptr);
    });
    cudaFree(dout16);
    return 0;
}
