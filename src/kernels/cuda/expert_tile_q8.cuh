#pragma once
// src/kernels/cuda/expert_tile_q8.cuh - grouped Q8_0 expert products (type 8) on SM120/SM121 INT8 tensor cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32), weights as M (16 rows) and activations as N (8 entries).
//
// Mirror of expert_tile.cuh for Q8_0 blobs:
// - Weights remain in the pack's native block_q8_0 layout (34 bytes = fp16 d + 32 int8 qs; 4 blocks = 136 bytes per
//   k=128 stage) and are staged non-OOB into SMEM via exact 9-part cp.async (8B + 16B).
// - Activations X (K=2048 -> 2304 B/row) and intermediate H (FF=512 -> 576 B/entry) use row-interleaved Q8_0
//   storage: [codes: K int8][scales: K/32 fp32], avoiding extra quantization launches between gate_up and down.
// - Accumulation sums strictly in k = 0..K/32-1 order, so every entry's H and Y are bitwise identical across all
//   window sizes, tile shapes, and group decompositions.

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "kernels/cuda/expert_tile.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::kernels::xt_q8 {

constexpr int kQ8_0 = 8;
constexpr int kChunk = 128;          ///< K values per cp.async stage (4 x block_q8_0 = 4 x k32 MMA)
constexpr int kQ80Bytes = 34;        ///< sizeof(block_q8_0): 2B fp16 d + 32B int8 qs
constexpr int kBlockBytes = 136;     ///< 4 x 34 B weight bytes per stage

template<int K>
__host__ __device__ constexpr int act_row_bytes() {
    return K + (K >> 5) * (int) sizeof(float);   // 2048 -> 2304 B, 512 -> 576 B
}

template<int K_, int TT_, int ROWS_, int NS_>
struct Q8Cfg {
    static constexpr int K = K_, TT = TT_, ROWS = ROWS_, NS = NS_, NT = 2 * ROWS_;
    static constexpr int ROWB = (K / 32) * kQ80Bytes;
    static constexpr int CB = kBlockBytes;
    static constexpr int WSZ = 144;    ///< 9 x 16B: pad (0 or 8) + 136 B weight chunk
    static constexpr int WP = 9;       ///< pieces per weight row (8x16B + 1x8B)
    static constexpr int KC = K / kChunk;
    // AST = 176 B (44 4B-words): 128 B int8 codes + 16 B scales + 32 B pad -> gcd(44, 32) = 4 -> zero bank conflicts
    // across (group=0..7, tig=0..3) when reading b0/b1!
    static constexpr int AST = 176;
    static constexpr int W_SLOT = ROWS * WSZ;
    static constexpr int A_SLOT = TT * AST;
    static constexpr int SLOT = W_SLOT + A_SLOT;
    static constexpr int SMEM = NS * SLOT;
    static_assert(K % kChunk == 0 && ROWS % 64 == 0 && TT % 8 == 0 && NS >= 2 && NS - 1 <= KC, "q8 tile shape");
    static_assert(NT <= 256 && SMEM <= 99 * 1024, "q8 tile occupancy & smem");
};

// ---- device helpers -------------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t load_u32_b2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}

__device__ __forceinline__ void mma_s8(int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                       uint32_t a3, uint32_t b0, uint32_t b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ uint32_t pack_s8x4(float v0, float v1, float v2, float v3, float inv) {
    int r0 = __float2int_rn(v0 * inv), r1 = __float2int_rn(v1 * inv);
    int r2 = __float2int_rn(v2 * inv), r3 = __float2int_rn(v3 * inv);
    uint32_t p;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;\n"
        "cvt.pack.sat.s8.s32.b32 %0, %3, %4, %0;\n"
        : "=r"(p) : "r"(r3), "r"(r2), "r"(r1), "r"(r0));
    return p;
}

__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(xt::smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(xt::smem_u32(dst)), "l"(src) : "memory");
}

// Quantizes `rows` FP32 rows of width K (2048) into row-interleaved Q8_0 (stride 2304 B).
// Runs with 512 threads = 16 warps per row (1 warp = 128 values = 4 blocks of 32).
template<int K>
__global__ void __launch_bounds__(512) quant_x_q8_kernel(const float* __restrict__ x, int rows, uint8_t* __restrict__ xq) {
    pdl_wait();
    pdl_launch_dependents();
    const int r = (int) blockIdx.x;
    if (r >= rows) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = (w << 7) + (lane << 2);
    const float4 v = *reinterpret_cast<const float4*>(x + (size_t) r * K + col);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint8_t* dst = xq + (size_t) r * act_row_bytes<K>();
    *reinterpret_cast<uint32_t*>(dst + col) = pack_s8x4(v.x, v.y, v.z, v.w, inv);
    const float s0 = __shfl_sync(0xffffffffu, d, 0);
    const float s1 = __shfl_sync(0xffffffffu, d, 8);
    const float s2 = __shfl_sync(0xffffffffu, d, 16);
    const float s3 = __shfl_sync(0xffffffffu, d, 24);
    if (lane == 0) *reinterpret_cast<float4*>(dst + K + (w << 4)) = make_float4(s0, s1, s2, s3);
}

template<int K, bool GU, class C, int NB>
__device__ __forceinline__ void item_loop_q8(uint8_t* smem, const uint8_t* const* rowp, int n, const int* s_arow,
                                             const uint8_t* __restrict__ X, float (&acc)[NB][4][4]) {
    constexpr int kActRowB = act_row_bytes<K>();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? C::ROWS / 2 + 8 * w + g : 16 * w + 2 * g + 1;

    constexpr int WS = (C::ROWS * C::WP + C::NT - 1) / C::NT;
    constexpr int AS = (C::TT * 9 + C::NT - 1) / C::NT;   // 8 code chunks + 1 scale chunk per entry
    const uint8_t* wsrc_even[WS];
    const uint8_t* wsrc_odd[WS];
    uint32_t wdst_even[WS], wdst_odd[WS];
    bool w16_even[WS], w16_odd[WS];
#pragma unroll
    for (int k = 0; k < WS; ++k) {
        const int id = tid + C::NT * k, r = id / C::WP, p = id - r * C::WP;
        if (C::ROWS * C::WP % C::NT == 0 || id < C::ROWS * C::WP) {
            const uint8_t* src = rowp[r];
            const unsigned mis = (unsigned) (reinterpret_cast<uintptr_t>(src) & 15u);
            const bool e0 = (mis == 0u);
            w16_even[k] = e0 ? (p < 8) : (p > 0);
            w16_odd[k]  = e0 ? (p > 0) : (p < 8);
            wsrc_even[k] = src + (e0 ? p * 16 : (p == 0 ? 0 : p * 16 - 8));
            wsrc_odd[k]  = src + (e0 ? (p == 0 ? 0 : p * 16 - 8) : p * 16);
            wdst_even[k] = (uint32_t) (r * C::WSZ + (e0 ? (p < 8 ? p * 16 : 128) : (p == 0 ? 8 : p * 16)));
            wdst_odd[k]  = (uint32_t) (r * C::WSZ + (e0 ? (p == 0 ? 8 : p * 16) : (p < 8 ? p * 16 : 128)));
        } else {
            wsrc_even[k] = nullptr;
            wsrc_odd[k] = nullptr;
            wdst_even[k] = wdst_odd[k] = 0u;
            w16_even[k] = w16_odd[k] = false;
        }
    }

    const uint8_t* asrc_k[AS];
    uint32_t adst_k[AS];
    bool a_is_scale[AS];
#pragma unroll
    for (int k = 0; k < AS; ++k) {
        const int id = tid + C::NT * k, t = id / 9, p = id - t * 9;
        if ((C::TT * 9 % C::NT == 0 || id < C::TT * 9) && t < n) {
            a_is_scale[k] = (p == 8);
            asrc_k[k] = X + (size_t) s_arow[t] * kActRowB + (p == 8 ? K : p * 16);
            adst_k[k] = (uint32_t) (t * C::AST + (p == 8 ? 128 : p * 16));
        } else {
            asrc_k[k] = nullptr;
            adst_k[k] = 0u;
            a_is_scale[k] = false;
        }
    }

    const auto load_w = [&](int q, int s) {
        uint8_t* ws = smem + (size_t) s * C::SLOT;
        const size_t q_off = (size_t) q * kBlockBytes;
        const bool odd = ((q & 1) != 0);
#pragma unroll
        for (int k = 0; k < WS; ++k) {
            if (C::ROWS * C::WP % C::NT != 0 && wsrc_even[k] == nullptr) continue;
            const uint8_t* src = (odd ? wsrc_odd[k] : wsrc_even[k]) + q_off;
            uint8_t* dst = ws + (odd ? wdst_odd[k] : wdst_even[k]);
            if (odd ? w16_odd[k] : w16_even[k]) cp16(dst, src);
            else cp8(dst, src);
        }
    };
    const auto load_a = [&](int q, int s) {
        uint8_t* as = smem + (size_t) s * C::SLOT + C::W_SLOT;
        const uint32_t sc_q = (uint32_t) (q << 4);
        const uint32_t cd_q = (uint32_t) (q * kChunk);
#pragma unroll
        for (int k = 0; k < AS; ++k) {
            if (asrc_k[k] == nullptr) continue;
            cp16(as + adst_k[k], asrc_k[k] + (a_is_scale[k] ? sc_q : cd_q));
        }
    };

#pragma unroll
    for (int q = 0; q < C::NS - 1; ++q) {
        load_w(q, q);
        load_a(q, q);
        xt::cp_commit();
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;

    const unsigned oa = (unsigned) (reinterpret_cast<uintptr_t>(rowp[ra]) & 15u);
    const unsigned ob = (unsigned) (reinterpret_cast<uintptr_t>(rowp[rb]) & 15u);

#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        xt::cp_wait<C::NS - 2>();
        __syncthreads();
        if (q + C::NS - 1 < C::KC) {
            const int qs = q + C::NS - 1;
            load_w(qs, qs % C::NS);
            load_a(qs, qs % C::NS);
        }
        xt::cp_commit();

        const uint8_t* W = smem + (size_t) (q % C::NS) * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
        const unsigned pada = (q & 1) ? (oa ^ 8u) : oa;
        const unsigned padb = (q & 1) ? (ob ^ 8u) : ob;
        const uint8_t* wpa = W + ra * C::WSZ + pada;
        const uint8_t* wpb = W + rb * C::WSZ + padb;

        auto step = [&]<int KS>() {
            const uint8_t* ba = wpa + KS * kQ80Bytes;
            const uint8_t* bb = wpb + KS * kQ80Bytes;
            const float dwa = __half2float(*reinterpret_cast<const __half*>(ba));
            const float dwb = __half2float(*reinterpret_cast<const __half*>(bb));
            uint32_t a0, a1, a2, a3;
            if constexpr ((KS & 1) == 0) {
                a0 = load_u32_b2(ba + 2 + 4 * c);
                a2 = load_u32_b2(ba + 18 + 4 * c);
                a1 = load_u32_b2(bb + 2 + 4 * c);
                a3 = load_u32_b2(bb + 18 + 4 * c);
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(ba + 2 + 4 * c);
                a2 = *reinterpret_cast<const uint32_t*>(ba + 18 + 4 * c);
                a1 = *reinterpret_cast<const uint32_t*>(bb + 2 + 4 * c);
                a3 = *reinterpret_cast<const uint32_t*>(bb + 18 + 4 * c);
            }
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const uint8_t* ar = A + (nb * 8 + g) * C::AST + KS * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ar + 4 * c);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ar + 16 + 4 * c);
                const float da0 = *reinterpret_cast<const float*>(A + (nb * 8 + 2 * c) * C::AST + 128 + KS * 4);
                const float da1 = *reinterpret_cast<const float*>(A + (nb * 8 + 2 * c + 1) * C::AST + 128 + KS * 4);
                int c0, c1, c2i, c3;
                mma_s8(c0, c1, c2i, c3, a0, a1, a2, a3, b0, b1);
                acc[nb][0][0] = fmaf((float) c0, dwa * da0, acc[nb][0][0]);
                acc[nb][0][1] = fmaf((float) c1, dwa * da1, acc[nb][0][1]);
                acc[nb][0][2] = fmaf((float) c2i, dwb * da0, acc[nb][0][2]);
                acc[nb][0][3] = fmaf((float) c3, dwb * da1, acc[nb][0][3]);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
    xt::cp_wait<0>();
    __syncthreads();
}

template<int K, class C>
__global__ void __launch_bounds__(C::NT, 2) gate_up_q8_kernel(xt::Plan P, NativeExpertLayout L,
                                                              const uint8_t* __restrict__ X, uint8_t* __restrict__ H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[C::ROWS];

    const int tid = threadIdx.x;
    const int nblk = 2 * (int) L.n_ff / C::ROWS;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    if (tid < 32) xt::find_tile<C::TT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], i0 = rblk * (C::ROWS / 2);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    for (int r = tid; r < C::ROWS; r += C::NT) {
        const bool up = r >= C::ROWS / 2;
        s_rowp[r] = blob + (up ? L.up_off : 0) + (size_t) (i0 + (up ? r - C::ROWS / 2 : r)) * C::ROWB;
    }
    if (tid < C::TT) s_arow[tid] = tid < n ? P.tok[e0 + tid] : 0;
    __syncthreads();

    const int lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    constexpr int S_H = C::ROWS / 2 + 4;   // 36 or 68 floats (4-float aligned for float4, padded against bank conflicts)
    float* s_h = reinterpret_cast<float*>(smem);
    constexpr int kHRowB = act_row_bytes<K == 2048 ? 512 : 512>();   // down width (L.n_ff) used dynamically below

    auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        item_loop_q8<K, true, C, NB>(smem, s_rowp, n, s_arow, X, acc);
        const int ch_local = 8 * w + g;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t < n) s_h[t * S_H + ch_local] = xt::swiglu(L, acc[nb][0][p], acc[nb][0][2 + p]);
            }
    };
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
    __syncthreads();

    const int n_ff = (int) L.n_ff;
    const size_t h_stride = (size_t) n_ff + (size_t) (n_ff >> 5) * sizeof(float);
    const int n_blk_total = n * (C::ROWS / 64);
    for (int bid = tid >> 3; bid < n_blk_total; bid += (C::NT >> 3)) {
        const int bq = (C::ROWS == 64) ? 0 : (bid & 1);
        const int t = (C::ROWS == 64) ? bid : (bid >> 1);
        const int sub = tid & 7;
        const float4 v = *reinterpret_cast<const float4*>(s_h + t * S_H + bq * 32 + sub * 4);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        const float d = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const uint32_t q4 = pack_s8x4(v.x, v.y, v.z, v.w, inv);
        uint8_t* h_row = H + (size_t) (e0 + t) * h_stride;
        const int g_ch = i0 + bq * 32;
        *reinterpret_cast<uint32_t*>(h_row + g_ch + sub * 4) = q4;
        if (sub == 0) *reinterpret_cast<float*>(h_row + n_ff + (g_ch >> 5) * 4) = d;
    }
    (void) kHRowB;
#else
    (void) P; (void) L; (void) X; (void) H;
    __trap();
#endif
}

template<int K, class C>
__global__ void __launch_bounds__(C::NT, 2) down_q8_kernel(xt::Plan P, NativeExpertLayout L,
                                                           const uint8_t* __restrict__ H, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    pdl_wait();
    pdl_launch_dependents();
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int s_t[3];
    __shared__ int s_arow[C::TT];
    __shared__ const uint8_t* s_rowp[C::ROWS];

    const int tid = threadIdx.x;
    const int nblk = (int) L.n_embd / C::ROWS;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    if (tid < 32) xt::find_tile<C::TT>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], n0 = rblk * C::ROWS;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    for (int r = tid; r < C::ROWS; r += C::NT) s_rowp[r] = blob + L.down_off + (size_t) (n0 + r) * C::ROWB;
    if (tid < C::TT) s_arow[tid] = e0 + tid;
    __syncthreads();

    const int lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    const int ch = n0 + 16 * w + 2 * g;
    auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        item_loop_q8<K, false, C, NB>(smem, s_rowp, n, s_arow, H, acc);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t < n) {
                    const float2 v = make_float2(acc[nb][0][p], acc[nb][0][2 + p]);
                    *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + ch) = v;
                }
            }
    };
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
#else
    (void) P; (void) L; (void) H; (void) out;
    __trap();
#endif
}

}  // namespace basalt::kernels::xt_q8
