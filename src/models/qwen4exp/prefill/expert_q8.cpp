// The prompt path's Q8_0 experts (type 8 at N x FF, gate, up and down) on the Blackwell INT8 tensor cores
// (prefill/moe_q8_0.hpp), the weights read in place from the blobs: the tokens' activations quantized once per layer,
// gate/up with fused SwiGLU into FP32 H rows, H to Q8_0, down into Dm's FP32 rows.
#include "experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_q8_0.hpp"

#include <algorithm>

namespace basalt::prefill {
using namespace detail;

namespace {

void q8_products(const Q8Ptrs& p, const q8_moe::BlobTable& t, const int32_t* bounds, int64_t max_rows, const int32_t* src,
                 int64_t tokens, int64_t rows_total, size_t down_off, float* dm, bool allow_dm16, cudaStream_t cs) {
    static const bool fuse_h = basalt::core::exp_flag("q8_fuse_h", 1) != 0;
    static const bool dm16_on = basalt::core::exp_flag("q8_dm16", 1) != 0;
    static const bool down64 = basalt::core::exp_flag("q8_down64", 0) != 0;
    const bool dm16 = allow_dm16 && dm16_on;
    const int n = t.n;
    q8_moe::write_table(t, p.blobs, cs);
    q8_moe::plan_blocks(bounds, n, p.blk_off, cs);
    const int64_t blocks = q8_moe::max_blocks(max_rows, n);
    q8_moe::Product gu;
    gu.blobs = p.blobs;
    gu.w_rows = 2 * FF;
    gu.w_cols = N;
    gu.n = n;
    gu.act = p.xa;
    gu.act_rows = tokens;
    gu.bounds = bounds;
    gu.blk_off = p.blk_off;
    gu.blocks = blocks;
    gu.ids = src;
    if (fuse_h) {
        gu.dst_q8 = p.ha;
        gu.dst_q8_rows = rows_total;
    } else {
        gu.dst = p.hf;
    }
    gu.ld_dst = FF;
    gu.swiglu = true;
    q8_moe::run(gu, cs);
    if (!fuse_h)
        q8_moe::quantize_range(p.hf, FF, FF, p.ha, rows_total, bounds, bounds + n, max_rows, cs);
    q8_moe::Product dn;
    dn.blobs = p.blobs;
    dn.w_off = down_off;
    dn.w_rows = N;
    dn.w_cols = FF;
    dn.n = n;
    dn.act = p.ha;
    dn.act_rows = rows_total;
    dn.bounds = bounds;
    dn.blk_off = p.blk_off;
    dn.blocks = blocks;
    if (dm16) dn.dst_bf16 = reinterpret_cast<uint16_t*>(dm);
    else dn.dst = dm;
    dn.down64 = down64;
    dn.ld_dst = N;
    q8_moe::run(dn, cs);
}

}  // namespace

bool Prefill::Run::Chunk::Experts::q8_flat() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the Q8_0 tensor cores (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Q8Ptrs p = q8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T);
    q8_moe::quantize_tokens(m.mixed32(T, m.cs), T, N, N, p.xa, m.cs);
    fused::group(m.ids, T * K, (int) K, E, p.grp, m.slot_dev, m.src_dev, m.cs);
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(p.grp) + E;
    const auto& f = lay.fmt[(size_t) l];
    const size_t per = (size_t) std::min<int>(q8_moe::kTableMax, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    for (int32_t e = 0; e < E;) {
        q8_moe::BlobTable t;
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < q8_moe::kTableMax; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                t.blob[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                t.blob[e - e0] = m.cache->device_slot(rs);
                ++owner.stats_.experts_resident;
            }
        }
        t.n = e - e0;
        if (k > k0) {
            wait_issued(k - 1);
            cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
        }
        core::progress_beat();
        q8_products(p, t, off_dev + e0, T * K, m.src_dev, T, T * K, f.down_off, m.Dm, true, m.cs);
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            cudaEventRecord(m.used[rel], m.cs);
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::q8_flush() {
    if (fp4_n == 0) return;
    if (gg_nslots > 0) cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
    const Q8Ptrs p = q8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T);
    q8_moe::BlobTable t;
    t.n = fp4_n;
    for (int i = 0; i < fp4_n; ++i) t.blob[i] = fp4_blob[i];
    const int64_t rows = m.bounds_host[fp4_j0 + (size_t) fp4_n] - m.bounds_host[fp4_j0];
    q8_products(p, t, m.bounds_dev + fp4_j0, rows, m.src_dev, T, T * K, lay.fmt[(size_t) l].down_off, m.Dm, false, m.cs);
    if (gg_nslots > 0) {
        const int rel_slot = gg_slots[gg_nslots - 1];
        cudaEventRecord(m.used[rel_slot], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
}

bool Prefill::Run::Chunk::Experts::Group::compute_q8(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    if (!stream_all && j % MMQ_GROUP != MMQ_GROUP - 1 && j + 1 < order.size()) return true;
    q8_flush();
    return true;
}

}  // namespace basalt::prefill
