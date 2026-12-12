// src/prefill/moe_q8_0.cu - see include/basalt/prefill/moe_q8_0.hpp.
#include "basalt/prefill/moe_q8_0.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::q8_moe {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 4 x block_q8_0 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kQ80Bytes = 34;                    // sizeof(block_q8_0): 2B fp16 d + 32B int8 qs
constexpr int kBlockBytes = 4 * kQ80Bytes;       // 136 bytes per 128 K values (8-byte aligned)
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad 8 + 136)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4 * 4;        // 2048 B (4 FP32 scales per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;   // 18432 B
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 73728 B (< 99 KiB)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8_moe: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15u) & ~(size_t) 15u; }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

__device__ __forceinline__ unsigned load_u32_b2(const uint8_t* p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return (unsigned) lo | ((unsigned) hi << 16);
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3,
                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d, float inv) {
    auto q1 = [&](float v) -> uint32_t {
        int iq = __float2int_rn(v * inv);
        iq = iq < -127 ? -127 : (iq > 127 ? 127 : iq);
        return (uint32_t) (uint8_t) (int8_t) iq;
    };
    return q1(a) | (q1(b) << 8) | (q1(c) << 16) | (q1(d) << 24);
}

// One warp processes 128 contiguous elements (four 32-element blocks): symmetric int8 [-127, 127], FP32 scales.
template <typename T>
__global__ void quantize_q8_0_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                     int8_t* __restrict__ codes, float* __restrict__ scales,
                                     const int32_t* __restrict__ first, const int32_t* __restrict__ end) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + r * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + r * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = pack_s8x4(v.x, v.y, v.z, v.w, inv);

    const float s0 = __shfl_sync(0xffffffffu, d, 0);
    const float s1 = __shfl_sync(0xffffffffu, d, 8);
    const float s2 = __shfl_sync(0xffffffffu, d, 16);
    const float s3 = __shfl_sync(0xffffffffu, d, 24);
    if (lane == 0) {
        *reinterpret_cast<float4*>(scales + r * (cols >> 5) + (g << 2)) = make_float4(s0, s1, s2, s3);
    }
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const int8_t* a_codes;
    const float* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int8_t* dst_q8_codes;
    float* dst_q8_scales;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

template <bool GATHER, bool SWIGLU>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const int8_t* a_codes,
                                           const float* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kNS * kAStage + stage * kBStage;
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + kACodeBytes + r * 16, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    // Load exact 136 bytes per row (4 block_q8_0) without reading past [src, src + 136).
    for (int i = threadIdx.x; i < kBR * 9; i += kThreads) {
        const int row = i / 9, part = i - row * 9;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBlockBytes;
        const uintptr_t mis16 = reinterpret_cast<uintptr_t>(src) & 15u;
        uint8_t* row_dst = bs + row * kBRowStride;
        if (mis16 == 0u) {
            if (part < 8) cp_async16(row_dst + part * 16, src + part * 16);
            else cp_async8(row_dst + 128, src + 128);
        } else {
            // mis16 == 8u (guaranteed since kBlockBytes and row_bytes are multiples of 8).
            if (part == 0) cp_async8(row_dst + 8, src);
            else cp_async16(row_dst + part * 16, src + part * 16 - 8);
        }
    }
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kBlockBytes;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        load_stage<GATHER, SWIGLU>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                                   w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_stage<GATHER, SWIGLU>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes,
                                       a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = smem + kNS * kAStage + st * kBStage;
            const float* asc = reinterpret_cast<const float*>(as + kACodeBytes);

            float4 sfa[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const float* rp = asc + (warp_m * 64 + mt * 16 + group) * 4;
                sfa[mt] = make_float4(rp[0], rp[1], rp[2], rp[3]);
            }
            const float* rp_hi[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) rp_hi[mt] = asc + (warp_m * 64 + mt * 16 + group + 8) * 4;
            float4 sfa_hi[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                sfa_hi[mt] = make_float4(rp_hi[mt][0], rp_hi[mt][1], rp_hi[mt][2], rp_hi[mt][3]);
            }

            const uint8_t* bp[4];
            const unsigned kt_pad = (unsigned) (kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                bp[r] = bs + sr * kBRowStride + pad;
            }

            auto step = [&]<int KS>() {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));

                float da0[4], da1[4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if constexpr (KS == 0) { da0[mt] = sfa[mt].x; da1[mt] = sfa_hi[mt].x; }
                    else if constexpr (KS == 1) { da0[mt] = sfa[mt].y; da1[mt] = sfa_hi[mt].y; }
                    else if constexpr (KS == 2) { da0[mt] = sfa[mt].z; da1[mt] = sfa_hi[mt].z; }
                    else { da0[mt] = sfa[mt].w; da1[mt] = sfa_hi[mt].w; }
                }

#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* blk = bp[r] + KS * kQ80Bytes;
                    const float db_own = __half2float(*reinterpret_cast<const __half*>(blk));
                    const float db0 = __shfl_sync(0xffffffffu, db_own, (2 * tig) * 4);
                    const float db1 = __shfl_sync(0xffffffffu, db_own, (2 * tig + 1) * 4);
                    const uint8_t* q = blk + 2;
                    unsigned b0, b1;
                    if constexpr ((KS & 1) == 0) {
                        b0 = load_u32_b2(q + 4 * tig);
                        b1 = load_u32_b2(q + 16 + 4 * tig);
                    } else {
                        b0 = *reinterpret_cast<const unsigned*>(q + 4 * tig);
                        b1 = *reinterpret_cast<const unsigned*>(q + 16 + 4 * tig);
                    }
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        int c0, c1, c2i, c3;
                        mma_s8(c0, c1, c2i, c3, af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                        acc[mt][r][0] = fmaf((float) c0, da0[mt] * db0, acc[mt][r][0]);
                        acc[mt][r][1] = fmaf((float) c1, da0[mt] * db1, acc[mt][r][1]);
                        acc[mt][r][2] = fmaf((float) c2i, da1[mt] * db0, acc[mt][r][2]);
                        acc[mt][r][3] = fmaf((float) c3, da1[mt] * db1, acc[mt][r][3]);
                    }
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();

    if constexpr (SWIGLU) {
        if (a.dst_q8_codes != nullptr) {
            __syncthreads();
            float* s_h = reinterpret_cast<float*>(smem);
            if (live) {
                const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
                const float cg = a.gate_softcap, cu = a.up_softcap;
                const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
                const int base_m = warp_m * 64 + group;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int lr = base_m + mt * 16 + h * 8;
                        if (first + lr >= cnt) continue;
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int lc = warp_n * 16 + r * 8 + 2 * tig;
                            const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                            const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                            float v0, v1;
                            if (a.gelu) {
                                v0 = __fmul_rn(gelu_tanh(g0), u0);
                                v1 = __fmul_rn(gelu_tanh(g1), u1);
                            } else {
                                const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                                const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                                const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                                const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                                v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                                v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                            }
                            *reinterpret_cast<float2*>(s_h + lr * 68 + lc) = make_float2(v0, v1);
                        }
                    }
                }
            }
            __syncthreads();
            const int grp8 = threadIdx.x >> 3, sub = threadIdx.x & 7;
            const int rows_here = min(kBT, cnt - first);
            const int n_qblk = rows_here * 2;
            for (int qb = grp8; qb < n_qblk; qb += (kThreads >> 3)) {
                const int lr = qb >> 1, bq = qb & 1;
                const float4 v = *reinterpret_cast<const float4*>(s_h + lr * 68 + bq * 32 + sub * 4);
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
                const float d = amax * (1.0f / 127.0f);
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int col4 = rb * 64 + bq * 32 + sub * 4;
                *reinterpret_cast<uint32_t*>(a.dst_q8_codes + out_row * a.half + col4) = pack_s8x4(v.x, v.y, v.z, v.w, inv);
                if (sub == 0)
                    *reinterpret_cast<float*>(a.dst_q8_scales + out_row * (a.half >> 5) + (col4 >> 5)) = d;
            }
            return;
        }
    }

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

// 64x64 (32 tokens x 32 cols per warp, 4 warps = 128 threads, 36 KiB SMEM -> >=2 CTAs/SM) down kernel (!SWIGLU).
constexpr int kBT64 = 64;
constexpr int kBR64 = 64;
constexpr int kThreads64 = 128;
constexpr int kACode64 = kBT64 * kBK;         // 8192 B
constexpr int kAScale64 = kBT64 * 4 * 4;      // 1024 B
constexpr int kAStage64 = kACode64 + kAScale64;   // 9216 B
constexpr int kBStage64 = kBR64 * kBRowStride;    // 9216 B
constexpr int kSmem64 = kNS * (kAStage64 + kBStage64);   // 36864 B

template <bool GATHER>
__global__ __launch_bounds__(kThreads64, 2) void gemm_down_64x64_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT64];

    const int y = blockIdx.y >> 1;
    const int half_t = blockIdx.y & 1;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT + half_t * kBT64;
    if (first >= cnt) return;
    const int rows_here = min(kBT64, cnt - first);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kBlockBytes;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < rows_here) tok_s[threadIdx.x] = a.ids[brow0 + threadIdx.x];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;   // 2 token halves (32 each) x 2 col halves (32 each)
    const bool live = warp_m * 32 < rows_here;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = warp_n * 32 + r * 8 + group;
        const uint8_t* base_row = w_src + (size_t) (rb * kBR64 + sr) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    auto load64 = [&](int stage, int kt) {
        uint8_t* as = smem + stage * kAStage64;
        uint8_t* bs = smem + kNS * kAStage64 + stage * kBStage64;
        for (int i = threadIdx.x; i < rows_here * 8; i += kThreads64) {
            const int r = i >> 3, q = i & 7;
            const int src_row = GATHER ? tok_s[r] : (brow0 + r);
            cp_async16(as + swa(r, q << 4), a.a_codes + (size_t) src_row * (size_t) a.w_cols + (size_t) kt * kBK + (q << 4));
        }
        if ((int) threadIdx.x < rows_here) {
            const int r = threadIdx.x;
            const int src_row = GATHER ? tok_s[r] : (brow0 + r);
            cp_async16(as + kACode64 + r * 16, a.a_scales + (size_t) src_row * (size_t) (a.w_cols >> 5) + (size_t) kt * 4);
        }
        for (int i = threadIdx.x; i < kBR64 * 9; i += kThreads64) {
            const int row = i / 9, part = i - row * 9;
            const uint8_t* src = w_src + (size_t) (rb * kBR64 + row) * row_bytes + (size_t) kt * kBlockBytes;
            const uintptr_t mis16 = reinterpret_cast<uintptr_t>(src) & 15u;
            uint8_t* row_dst = bs + row * kBRowStride;
            if (mis16 == 0u) {
                if (part < 8) cp_async16(row_dst + part * 16, src + part * 16);
                else cp_async8(row_dst + 128, src + 128);
            } else {
                if (part == 0) cp_async8(row_dst + 8, src);
                else cp_async16(row_dst + part * 16, src + part * 16 - 8);
            }
        }
    };

    float acc[2][4][4] = {};
    if (0 < nkt) load64(0, 0);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt) load64((kt + 1) & 1, kt + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStage64;
            const uint8_t* bs = smem + kNS * kAStage64 + st * kBStage64;
            const float* asc = reinterpret_cast<const float*>(as + kACode64);

            float4 sfa[2], sfa_hi[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const float* rp = asc + (warp_m * 32 + mt * 16 + group) * 4;
                sfa[mt] = make_float4(rp[0], rp[1], rp[2], rp[3]);
                const float* rph = asc + (warp_m * 32 + mt * 16 + group + 8) * 4;
                sfa_hi[mt] = make_float4(rph[0], rph[1], rph[2], rph[3]);
            }

            const uint8_t* bp[4];
            const unsigned kt_pad = (unsigned) (kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = warp_n * 32 + r * 8 + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                bp[r] = bs + sr * kBRowStride + pad;
            }

            auto step = [&]<int KS>() {
                unsigned af[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 32 + mt * 16 + a_row, KS * 32 + a_col)));

                float da0[2], da1[2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if constexpr (KS == 0) { da0[mt] = sfa[mt].x; da1[mt] = sfa_hi[mt].x; }
                    else if constexpr (KS == 1) { da0[mt] = sfa[mt].y; da1[mt] = sfa_hi[mt].y; }
                    else if constexpr (KS == 2) { da0[mt] = sfa[mt].z; da1[mt] = sfa_hi[mt].z; }
                    else { da0[mt] = sfa[mt].w; da1[mt] = sfa_hi[mt].w; }
                }

#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* blk = bp[r] + KS * kQ80Bytes;
                    const float db_own = __half2float(*reinterpret_cast<const __half*>(blk));
                    const float db0 = __shfl_sync(0xffffffffu, db_own, (2 * tig) * 4);
                    const float db1 = __shfl_sync(0xffffffffu, db_own, (2 * tig + 1) * 4);
                    const uint8_t* q = blk + 2;
                    unsigned b0, b1;
                    if constexpr ((KS & 1) == 0) {
                        b0 = load_u32_b2(q + 4 * tig);
                        b1 = load_u32_b2(q + 16 + 4 * tig);
                    } else {
                        b0 = *reinterpret_cast<const unsigned*>(q + 4 * tig);
                        b1 = *reinterpret_cast<const unsigned*>(q + 16 + 4 * tig);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        int c0, c1, c2i, c3;
                        mma_s8(c0, c1, c2i, c3, af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                        acc[mt][r][0] = fmaf((float) c0, da0[mt] * db0, acc[mt][r][0]);
                        acc[mt][r][1] = fmaf((float) c1, da0[mt] * db1, acc[mt][r][1]);
                        acc[mt][r][2] = fmaf((float) c2i, da1[mt] * db0, acc[mt][r][2]);
                        acc[mt][r][3] = fmaf((float) c3, da1[mt] * db1, acc[mt][r][3]);
                    }
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (!live) return;

    const int base_m = warp_m * 32 + group;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = base_m + mt * 16 + h * 8;
            if (lr >= rows_here) continue;
            const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int col = rb * kBR64 + warp_n * 32 + r * 8 + 2 * tig;
                const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                if (a.dst_bf16)
                    *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                else if (a.dst_f16)
                    *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                else
                    *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    const size_t sc = ((size_t) rows * (size_t) (cols >> 5) * sizeof(float) + 15u) & ~(size_t) 15u;
    return scale_off(rows, cols) + sc;
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill q8_moe: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    ck("plan_blocks");
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill q8_moe: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<int8_t*>(act);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(act) + scale_off(rows, cols));
    quantize_q8_0_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, scales, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill q8_moe: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<int8_t*>(act);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(act) + scale_off(rows, cols));
    quantize_q8_0_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, scales, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill q8_moe: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<int8_t*>(act);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(act) + scale_off(act_rows, cols));
    quantize_q8_0_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, scales, first, end);
    ck("quantize_range");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill q8_moe: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024 || (p.w_off & 7u) != 0u || (p.stride & 7u) != 0u) {
        basalt::log::error("basalt", "prefill q8_moe: bad shape [%lld x %lld] n=%d w_off=%zu stride=%zu",
                           (long long) p.w_rows, (long long) p.w_cols, p.n, p.w_off, p.stride);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill q8_moe: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true>);
        opt(gemm_kernel<false, true>);
        opt(gemm_kernel<true, false>);
        opt(gemm_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    if (p.dst_q8 != nullptr && (!p.swiglu || p.dst_q8_rows <= 0)) {
        basalt::log::error("basalt", "prefill q8_moe: dst_q8 requires swiglu and dst_q8_rows > 0");
        std::exit(1);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const int8_t*>(p.act);
    a.a_scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(p.act) + scale_off(p.act_rows, p.w_cols));
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.dst_bf16 = p.dst_bf16;
    a.half = (int) (p.w_rows / 2);
    if (p.dst_q8 != nullptr) {
        a.dst_q8_codes = static_cast<int8_t*>(p.dst_q8);
        a.dst_q8_scales = reinterpret_cast<float*>(
            static_cast<uint8_t*>(p.dst_q8) + scale_off(p.dst_q8_rows, (int64_t) a.half));
    }
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    cudaStream_t s = (cudaStream_t) stream;
    if (!p.swiglu && p.down64) {
        const dim3 g64((unsigned) (p.w_rows / kBR64), (unsigned) (p.blocks * 2));
        if (p.ids) gemm_down_64x64_kernel<true><<<g64, kThreads64, kSmem64, s>>>(a);
        else       gemm_down_64x64_kernel<false><<<g64, kThreads64, kSmem64, s>>>(a);
        ck("run/down64");
        return;
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    if (p.ids && p.swiglu)       gemm_kernel<true, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::q8_moe
