// tests/kernels/moe_q8_tile_parity.cpp - moe_ffn.hpp's SM121 INT8 tensor-core decode tiles on Q8_0 experts (type 8:
// 34 bytes per 32 values, no tail) at Qwen4-35B-A3B geometry (hidden 2048, expert width 512, 256 experts, 8 used).
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;

namespace {
constexpr int H = 2048, F = 512, E = 256, K = 8;
constexpr size_t kXRowBytes = H + (H / 32) * 4;   // 2304 B
constexpr size_t kHRowBytes = F + (F / 32) * 4;   // 576 B
std::mt19937 rng(23);
int fails = 0;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down_(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

struct Mat {
    int rows, cols;
    std::vector<uint8_t> bytes;
    double at(int r, int c) const {
        const uint8_t* blk = &bytes[((size_t) r * (cols / 32) + c / 32) * 34u];
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        return (double) __half2float(__ushort_as_half(d16)) * (double) (int8_t) blk[2 + c % 32];
    }
};

Mat random_q8_0(int rows, int cols) {
    Mat m{rows, cols, std::vector<uint8_t>((size_t) rows * (cols / 32) * 34u)};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                v[i] = 0.04f * nd(rng);
                amax = std::max(amax, std::fabs(v[i]));
            }
            const uint16_t d16 = __half_as_ushort(__float2half(amax / 127.0f));
            const float d = __half2float(__ushort_as_half(d16));
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* blk = &m.bytes[((size_t) r * (cols / 32) + b) * 34u];
            std::memcpy(blk, &d16, 2);
            for (int i = 0; i < 32; ++i) {
                int q = std::max(-127, std::min(127, (int) std::lrintf(v[i] * inv)));
                blk[2 + i] = (uint8_t) (int8_t) q;
            }
        }
    }
    return m;
}

std::vector<double> quant_act_ref(const float* x, int cols) {
    std::vector<double> q((size_t) cols);
    for (int b = 0; b < cols / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const double d = (double) amax / 127.0;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int iv = std::max(-127, std::min(127, (int) std::lrintf(x[b * 32 + i] * inv)));
            q[(size_t) b * 32 + i] = (double) iv * d;
        }
    }
    return q;
}

double deq_h_val(const uint8_t* row, int c) {
    float d;
    std::memcpy(&d, row + F + (c / 32) * 4, 4);
    return (double) d * (double) (int8_t) row[c];
}

struct Stat {
    double max_abs = 0, sum_sq = 0, sum_ref = 0;
    void add(double got, double ref) {
        const double d = std::fabs(got - ref);
        max_abs = std::max(max_abs, d);
        sum_sq += d * d;
        sum_ref += ref * ref;
    }
};

void report(const char* what, const char* vs, const Stat& s, double tol, double ref_max) {
    const double rel = s.max_abs / std::max(ref_max, 1e-30);
    const bool ok = rel <= tol;
    std::printf("  %-14s vs %-32s max abs %.3e  max rel %.3e  rms rel %.3e  %s\n", what, vs, s.max_abs, rel,
                std::sqrt(s.sum_sq / std::max(s.sum_ref, 1e-30)), ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const size_t mat_gu = (size_t) F * (H / 32) * 34u, mat_d = (size_t) H * (F / 32) * 34u;
    const size_t blob = 2 * mat_gu + mat_d;
    std::printf("Q8_0 expert tiles: hidden %d, expert width %d, %d experts, %d used; blob %zu bytes\n", H, F, E, K, blob);
    if (blob != 3342336) { std::printf("blob size FAIL\n"); return 1; }

    std::vector<uint8_t> hexperts((size_t) E * blob, 0);
    std::vector<Mat> gate, upm, dn;
    gate.reserve(E); upm.reserve(E); dn.reserve(E);
    for (int e = 0; e < E; ++e) {
        gate.push_back(random_q8_0(F, H));
        upm.push_back(random_q8_0(F, H));
        dn.push_back(random_q8_0(H, F));
        uint8_t* b = &hexperts[(size_t) e * blob];
        std::memcpy(b, gate[e].bytes.data(), mat_gu);
        std::memcpy(b + mat_gu, upm[e].bytes.data(), mat_gu);
        std::memcpy(b + 2 * mat_gu, dn[e].bytes.data(), mat_d);
    }
    uint8_t* dexp = up(hexperts);
    std::vector<unsigned long long> tbl(E);
    for (int e = 0; e < E; ++e) tbl[(size_t) e] = (unsigned long long) (uintptr_t) (dexp + (size_t) e * blob);
    unsigned long long* dtb = up(tbl);

    moe::Experts ex;
    ex.n_expert = E;
    ex.hidden = H;
    ex.ff = F;
    ex.type = 8;
    const basalt::kernels::NativeExpertLayout nat_L = basalt::kernels::native_expert_layout(8, 8, H, F, 0.0f, 8);
    constexpr int RW = 128, PW = RW * K;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gx((size_t) RW * H);
    for (float& v : gx) v = 0.05f * nd(rng);
    for (int t = 0; t < RW; ++t) gx[(size_t) t * H + rng() % H] *= 12.0f;
    float* dgx = up(gx);

    uint8_t *xq_buf, *th_buf, *nat_xq, *nat_scr;
    float *ty, *y_nat;
    unsigned long long* tptr;
    int32_t *tst, *tng, *tdst, *ttok;
    CK(cudaMalloc(&xq_buf, (size_t) RW * kXRowBytes));
    CK(cudaMalloc(&th_buf, (size_t) PW * kHRowBytes));
    CK(cudaMalloc(&ty, (size_t) PW * H * sizeof(float)));
    CK(cudaMalloc(&y_nat, (size_t) PW * H * sizeof(float)));
    CK(cudaMalloc(&nat_xq, (size_t) RW * (H / 32) * 36u));
    CK(cudaMalloc(&nat_scr, basalt::kernels::native_expert_scratch_bytes(nat_L, PW)));
    CK(cudaMalloc(&tptr, (size_t) PW * sizeof(unsigned long long)));
    CK(cudaMalloc(&tst, (size_t) (PW + 2) * sizeof(int32_t)));
    CK(cudaMalloc(&tng, sizeof(int32_t)));
    CK(cudaMalloc(&tdst, (size_t) PW * sizeof(int32_t)));
    CK(cudaMalloc(&ttok, (size_t) PW * sizeof(int32_t)));

    auto run_tile = [&](int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y,
                        std::vector<uint8_t>& hraw) {
        int32_t* dgi = up(gi);
        basalt::kernels::moe_plan(dgi, n, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
        CK(cudaMemset(ty, 0, (size_t) n * K * H * sizeof(float)));
        moe::gate_up_tile(ex, tp, dgx + (size_t) t0 * H, n, reinterpret_cast<uint16_t*>(xq_buf),
                          reinterpret_cast<uint16_t*>(th_buf), nullptr);
        moe::down_tile(ex, tp, reinterpret_cast<const uint16_t*>(th_buf), ty, nullptr);
        CK(cudaDeviceSynchronize());
        y = down_(ty, (size_t) n * K * H);
        const auto htmp = down_(th_buf, (size_t) n * K * kHRowBytes);
        const auto dst = down_(tdst, (size_t) n * K);
        hraw.assign((size_t) n * K * kHRowBytes, 0);
        for (int en = 0; en < n * K; ++en)
            std::memcpy(&hraw[(size_t) dst[(size_t) en] * kHRowBytes], &htmp[(size_t) en * kHRowBytes], kHRowBytes);
        cudaFree(dgi);
    };

    auto run_native = [&](int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y) {
        int32_t* dgi = up(gi);
        basalt::kernels::moe_plan(dgi, n, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
        basalt::kernels::quantize_q8_1_rows(dgx + (size_t) t0 * H, n, H, nat_xq, nullptr);
        CK(cudaMemset(y_nat, 0, (size_t) n * K * H * sizeof(float)));
        basalt::kernels::native_expert_grouped(nat_L, tptr, tst, tng, tdst, ttok, n * K, n * K, nat_xq, nat_scr, y_nat,
                                               nullptr, 0);
        CK(cudaDeviceSynchronize());
        y = down_(y_nat, (size_t) n * K * H);
        cudaFree(dgi);
    };

    auto choices = [&](int n, int spread) {
        std::vector<int32_t> gi((size_t) n * K);
        for (int t = 0; t < n; ++t) {
            std::vector<int> all(E);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.begin() + spread, rng);
            for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[(size_t) k];
        }
        return gi;
    };

    std::printf("parity vs CPU double reference and native_expert_grouped across T=1,2,4,8,16,32,64:\n");
    for (const int n : {1, 2, 4, 8, 16, 32, 64}) {
        const auto gi = choices(n, n >= 16 ? 32 : E);   // T>=16 exercises partial groups with n % 8 != 0
        std::vector<float> y_tile, y_ref_nat;
        std::vector<uint8_t> hraw;
        run_tile(0, n, gi, y_tile, hraw);
        run_native(0, n, gi, y_ref_nat);

        Stat sh_cpu, sy_cpu, sy_nat;
        double hmax = 0, ymax = 0, ynatmax = 0;
        const int step_p = n <= 4 ? 1 : 7;
        for (int p = 0; p < n * K; p += step_p) {
            const int t = p / K, e = gi[(size_t) p];
            const auto xr = quant_act_ref(&gx[(size_t) t * H], H);
            const uint8_t* hrow = &hraw[(size_t) p * kHRowBytes];
            for (int r = 0; r < F; ++r) {
                double g = 0, u = 0;
                for (int c = 0; c < H; ++c) {
                    g += gate[e].at(r, c) * xr[(size_t) c];
                    u += upm[e].at(r, c) * xr[(size_t) c];
                }
                const double href = g / (1.0 + std::exp(-g)) * u;
                hmax = std::max(hmax, std::fabs(href));
                sh_cpu.add(deq_h_val(hrow, r), href);
            }
            for (int c = 0; c < H; c += 17) {
                double a = 0;
                for (int r = 0; r < F; ++r) a += dn[e].at(c, r) * deq_h_val(hrow, r);
                ymax = std::max(ymax, std::fabs(a));
                sy_cpu.add(y_tile[(size_t) p * H + c], a);
                ynatmax = std::max(ynatmax, std::fabs((double) y_ref_nat[(size_t) p * H + c]));
                sy_nat.add(y_tile[(size_t) p * H + c], y_ref_nat[(size_t) p * H + c]);
            }
        }
        std::printf("  [T=%2d pairs=%3d]\n", n, n * K);
        report("    gate_up H", "CPU double (Q8_0 weights)", sh_cpu, 1.5e-2, hmax);
        report("    down Y", "CPU double (quantized H)", sy_cpu, 2e-5, ymax);
        report("    tile Y", "native_expert_grouped", sy_nat, 2.5e-2, ynatmax);
    }

    std::printf("bitwise invariance across T=1,8,31,64,128 (Q8Narrow / Q8Mid / Q8Wide):\n");
    {
        int bad = 0;
        for (const int spread : {E, 12}) {
            const auto all = choices(RW, spread);
            std::vector<float> y1;
            std::vector<uint8_t> h1;
            run_tile(5, 1, std::vector<int32_t>(all.begin() + 5 * K, all.begin() + 6 * K), y1, h1);
            for (const auto& [t0, n] : {std::pair<int, int>{2, 8}, {0, 31}, {0, 64}, {0, 128}}) {
                std::vector<float> yy;
                std::vector<uint8_t> hh;
                run_tile(t0, n, std::vector<int32_t>(all.begin() + (size_t) t0 * K, all.begin() + (size_t) (t0 + n) * K),
                         yy, hh);
                const int row = 5 - t0;
                const bool same = !std::memcmp(&yy[(size_t) row * K * H], y1.data(), (size_t) K * H * sizeof(float)) &&
                                  !std::memcmp(&hh[(size_t) row * K * kHRowBytes], h1.data(), (size_t) K * kHRowBytes);
                std::printf("  experts from %3d, T=%3d, row=%d: h and y %s\n", spread, n, row,
                            same ? "bitwise equal" : "DIFFER");
                bad += !same;
            }
        }
        fails += bad != 0;
    }

    std::printf("microbench: moe_tile_q8 vs native_expert_grouped (GB10 sm_121):\n");
    for (const auto& [rows, spread] : {std::pair<int, int>{1, E}, {3, E}, {8, E}, {16, 32}, {32, 32}, {64, 32}, {128, 32}}) {
        const auto gi = choices(rows, spread);
        int32_t* dgi = up(gi);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, rows * K};
        auto bench_us = [&](auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            cudaEvent_t a, b;
            cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < 80; ++i) fn();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return (double) ms * 1000.0 / 80.0;
        };
        const double tile_us = bench_us([&] {
            basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            moe::gate_up_tile(ex, tp, dgx, rows, reinterpret_cast<uint16_t*>(xq_buf),
                              reinterpret_cast<uint16_t*>(th_buf), nullptr);
            moe::down_tile(ex, tp, reinterpret_cast<const uint16_t*>(th_buf), ty, nullptr);
        });
        const double nat_us = bench_us([&] {
            basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            basalt::kernels::quantize_q8_1_rows(dgx, rows, H, nat_xq, nullptr);
            basalt::kernels::native_expert_grouped(nat_L, tptr, tst, tng, tdst, ttok, rows * K, rows * K, nat_xq,
                                                   nat_scr, y_nat, nullptr, 0);
        });
        std::printf("  T=%3d pairs=%4d: tile_q8=%7.1f us  native_grouped=%7.1f us  speedup=%.2fx\n",
                    rows, rows * K, tile_us, nat_us, nat_us / tile_us);
        cudaFree(dgi);
    }

    cudaFree(dtb); cudaFree(dgx); cudaFree(xq_buf); cudaFree(th_buf); cudaFree(ty); cudaFree(y_nat);
    cudaFree(nat_xq); cudaFree(nat_scr); cudaFree(tptr); cudaFree(tst); cudaFree(tng); cudaFree(tdst); cudaFree(ttok);
    cudaFree(dexp);
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
