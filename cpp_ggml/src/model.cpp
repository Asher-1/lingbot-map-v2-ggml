// LingBot-Map 2.0 online streaming graph in pure ggml.
//
// Function-by-function mirror of lingbot_map2: Stream._online (aggregator/stream.py),
// Aggregator.embed / pack_tokens / finish_global (aggregator/base.py), Block and the
// DINOv3 encoder (layers/block.py, layers/dinov3), the paged KV cache semantics
// (layers/flashinfer_cache.py), CameraHead (heads/camera_head.py) and DPTHead
// (heads/dpt_head.py). Token tensors are [C, T, B]; attention tensors are GGML's
// [head_dim, T, heads, B]. See cpp_ggml/README.md for the precision contract.
#include "lingbot_map2.h"
#include "backend.h"
#include "exact_attn.h"
#include "gguf_loader.h"

#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-alloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lingbot {
namespace {

constexpr int kDim        = 1024;
constexpr int kHeads      = 16;
constexpr int kHeadDim    = 64;
constexpr int kHalf       = kHeadDim / 2;
constexpr int kLayers     = 24;
constexpr int kSpecial    = 5;
constexpr int kPatch      = 16;
constexpr int kCameraIters = 4;
constexpr int kCameraDepth = 4;
constexpr float kScale     = 0.125f; // 1 / sqrt(kHeadDim)
constexpr float kLnEps     = 1e-5f;
constexpr const char * kGraphVersion = "gcr-v2";

// Attention geometry of the two transformer stacks.
struct attn_shape { int64_t dim, heads, head_dim; };
constexpr attn_shape kAgg{kDim, kHeads, kHeadDim};         // encoder, frame and global blocks
constexpr attn_shape kCam{2 * kDim, kHeads, 2 * kHeadDim}; // camera trunk
constexpr float kCamScale = 0.0883883476f;                   // 1 / sqrt(128)

ggml_type kv_type(kv_dtype d) {
    switch (d) {
        case kv_dtype::bf16: return GGML_TYPE_BF16;
        case kv_dtype::f16:  return GGML_TYPE_F16;
        case kv_dtype::f32:  return GGML_TYPE_F32;
    }
    return GGML_TYPE_BF16;
}

// Everything one stream keeps on the backend between steps: uploaded inputs,
// RoPE tables, the paged patch/special KV pool (one K/V tensor per global
// layer) and the per-iteration camera banks. All tensors are allocated in one
// buffer that is cleared to zero at load.
struct stream_state {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    int width = 0, height = 0, pp_w = 0, pp_h = 0, patches = 0;
    int scale = 0, window = 0, pages = 0, max_frames = 0;
    int64_t kv_total = 0;            // pages * patches + max_frames * kSpecial
    int64_t visible = 0;            // pool rows exposed to the pending step (a dense prefix of the pool)
    int64_t bucket = 0;             // pool rows the pending step attends: visible rounded up to kBucket, the tail is masked
    bool f16_pool = false;          // the backend runs flash-attention on F16 K/V natively (CUDA, CPU), else bf16
    bool f32_acc = false;          // request F32 GEMM accumulation (Vulkan accumulates F16 by default, CUDA and CPU do not need it)
    bool cuda_graphs = false;       // CUDA backend: the step graph keeps one shape across steps (writes through ggml_set_rows, bucketed masked attention) so a captured CUDA graph replays
    ggml_tensor * input = nullptr;  // [W, H, 3, scale] RGB in [0, 1]
    ggml_tensor * mean = nullptr;   // [3]
    ggml_tensor * std = nullptr;    // [3]
    ggml_tensor * one = nullptr;    // [1] = 1.0
    // RoPE tables in the paired layout of rotate_half: [64, T], channel c
    // carries cos[c % 32] and the signed sin (-sin[c] for c < 32, +sin[c - 32]
    // above), so one fused-multiply-add per element applies the rotation.
    ggml_tensor * enc_cos = nullptr;    // [64, patches]  encoder RoPE, checkpoint periods
    ggml_tensor * enc_sin = nullptr;
    ggml_tensor * frame_cos = nullptr;  // [64, 581] frame-block RoPE, identity on specials
    ggml_tensor * frame_sin = nullptr;
    ggml_tensor * prefix_cos = nullptr; // [64, scale * 581] 3D RoPE of the prefix batch
    ggml_tensor * prefix_sin = nullptr;
    ggml_tensor * rope_cos = nullptr;   // [64, 581] 3D RoPE of the pending streaming frame
    ggml_tensor * rope_sin = nullptr;
    // Key axis of the pools: [patch pages | chronological special tokens]. A
    // frame keeps its special tokens after its patch page left the window
    // (PagedKVCache). Every frame a step attends to sits in one of the first
    // pages, so the keys PagedKVCache.begin() exposes at a step are a dense
    // prefix of the pool and the attention needs neither a page table nor a
    // mask. While the ring fills up, a fresh page would overwrite the special
    // tokens, so the region moves one page down at every such step (see
    // graph_builder::shift_specials).
    int64_t special_at = 0;         // first row of the chronological special tokens
    bool shift = false;             // this step moves the special region down by one page
    ggml_tensor * pool_k = nullptr;     // [64, kv_total, heads*layers] pool type, K of every global layer (see pool_type);
    ggml_tensor * pool_v = nullptr;     // one tensor per K/V so the special move is a single gather/scatter
    std::vector<ggml_tensor *> bank_k;  // [128, max_frames, 16] F32, per (iteration, layer)
    std::vector<ggml_tensor *> bank_v;  // same layout
    ggml_tensor * pos[4] = {nullptr, nullptr, nullptr, nullptr}; // DPT positional embeddings of projects 0..3 [w, h, c, 1]
    ggml_tensor * pos_out = nullptr;  // [W, H, 128] before output_conv2
    // Step-invariance state (CUDA): the additive masks are persistent 1-D rows
    // (the graph views [extent, 1], which the ggml CUDA kernels broadcast and
    // the exact kernel reads directly), and the set_rows index tensors carry
    // the per-step destinations. All of them live in this buffer at fixed
    // addresses; only their contents change per step (model::online). A fixed
    // poisoned K cannot replace the masks: the sign of q·k depends on the
    // query, so poisoned rows can dominate the softmax instead of dropping
    // out of it.
    ggml_tensor * pool_mask = nullptr;   // F16 [kv_total]: 0 = visible row, -inf = hidden
    ggml_tensor * bank_mask = nullptr;   // F16 [max_frames]: same for the camera banks
    ggml_tensor * idx_page = nullptr;    // I32 [patches]: pool rows of the fresh patch page
    ggml_tensor * idx_special = nullptr; // I32 [kSpecial]: pool rows of the fresh special tokens
    ggml_tensor * idx_bank = nullptr;    // I32 [1]: bank row of the streaming frame
    ggml_tensor * idx_shift_src = nullptr; // I32 [shift_rows, heads]: gather rows of the special move (get_rows needs one row per head)
    ggml_tensor * idx_shift_dst = nullptr; // I32 [shift_rows]: scatter rows of the special move

    // The patch page of a frame. The first `pages` frames get their own page;
    // afterwards a frame reuses the page of the frame that leaves the window
    // at that step (frames i < scale or i >= max(scale, count + 1 - window)
    // are exposed), so a transient step never touches a visible page and the
    // next step at the same frame index rewrites the same page. The visible
    // pages are then exactly the first ones.
    int slot(int frame) const {
        int s = frame;
        while (s >= pages) s -= window;
        return s;
    }
    // Rows of the pool exposed at the step of frame index `frame`: the pages
    // of the visible frames followed by the chronological special tokens.
    int64_t visible_rows(int frame) const {
        return std::min<int64_t>(frame + 1, pages) * patches + static_cast<int64_t>(frame + 1) * kSpecial;
    }
    // The streaming step attends a bucket-aligned extent so the graph keeps
    // one shape across steps and a captured CUDA graph replays. The tail rows
    // hold poisoned K/V (upload_constants): their score collapses to exp(0)
    // exactly, so they drop out of the softmax like masked rows. The bucket
    // covers four tokens per frame: in the fill-up phase (581 rows per step)
    // the graph rebuilds every fourth step, in the steady state (5 rows per
    // step) every ~465th.
    int64_t bucket_rows(int64_t vis) const {
        const int64_t unit = int64_t(patches + kSpecial) * 4;
        return std::min<int64_t>((vis + unit - 1) / unit * unit, kv_total);
    }
    // The step of frame `count` needs a fresh page exactly where the special
    // tokens start (the ring is not full yet): move them first. A later step
    // at the same frame index finds them already moved.
    bool needs_shift(int count) const {
        return count != 0 && count < pages && special_at == static_cast<int64_t>(count) * patches;
    }
    // Rows the special move copies every step: the fill-up live region plus
    // padding rows that copy in place.
    int64_t shift_rows() const { return static_cast<int64_t>(pages) * kSpecial; }
};

// Storage type of the K/V pool: F32 for an F32 cache. The Python cache is bf16
// and its values are exactly representable in F16, so backends whose
// flash-attention kernels take F16 K/V directly (CUDA, CPU) store it as F16.
// Vulkan keeps the bf16 type: its BF16 flash-attention variant accumulates in
// F32, while its F16 variant accumulates the output in F16 and drifts over a
// long KV axis.
ggml_type pool_type(ggml_type kv, bool f16_pool) {
    return kv == GGML_TYPE_F32 ? GGML_TYPE_F32 : (f16_pool ? GGML_TYPE_F16 : kv);
}

struct qkv_split { ggml_tensor * q; ggml_tensor * k; ggml_tensor * v; };

struct graph_builder {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    const gguf_loader * file = nullptr;
    const std::unordered_map<std::string, ggml_tensor *> * derived = nullptr;
    stream_state * st = nullptr;
    int count = 0;     // committed frames before this step (prefix batch when 0)
    int frames = 1;   // frames processed by this step
    ggml_type kv = GGML_TYPE_BF16;
    bool dump = false;     // materialise `captures` for --dump-*, see snap()
    mutable std::string error;
    ggml_tensor * pose_enc   = nullptr; // [9, frames], activated (fov relu)
    ggml_tensor * depth      = nullptr; // [W*H, frames]
    ggml_tensor * depth_conf = nullptr; // [W*H, frames]
    mutable std::vector<std::pair<std::string, ggml_tensor *>> captures;
    // Debug snapshot: copied right after the producer runs and flagged as a
    // graph output so the allocator never recycles its memory before readback.
    void snap(const std::string & name, ggml_tensor * t) const {
        auto * s = ggml_cont(ctx, t);
        ggml_set_name(s, name.c_str());
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        captures.emplace_back(name, s);
    }

    bool failed() const { return !error.empty(); }
    bool fail(const char * what) const {
        if (error.empty()) error = what;
        return false;
    }

    // ---- weights ---------------------------------------------------------

    // `derived` holds load-time products (F32 conv kernels, masked DINO qkv
    // biases, channel-permuted global-block projections) under the checkpoint
    // name of their source tensor.
    ggml_tensor * find(const std::string & name) const {
        if (auto it = derived->find(name); it != derived->end()) return it->second;
        return file->require(name);
    }
    ggml_tensor * bias(const std::string & prefix) const { return find(prefix + ".bias"); }

    ggml_tensor * affine(ggml_tensor * x, const std::string & prefix) const {
        x = ggml_mul(ctx, x, find(prefix + ".weight"));
        if (auto * b = bias(prefix)) x = ggml_add(ctx, x, b);
        return x;
    }
    ggml_tensor * norm(ggml_tensor * x, const std::string & prefix, float eps = kLnEps) const {
        return affine(ggml_norm(ctx, x, eps), prefix);
    }
    // Backends that accumulate GEMMs in F16 (Vulkan) are asked for F32 accumulation
    // (the bf16 weights run under autocast in Python); on CUDA the request would
    // only force the cuBLAS F32 compute type, which is slower for no gain.
    void gemm(ggml_tensor * y) const {
        if (st->f32_acc) ggml_prec_set_acc(y, GGML_PREC_F32);
    }
    ggml_tensor * linear(ggml_tensor * x, const std::string & prefix) const {
        auto * w = find(prefix + ".weight");
        auto * y = ggml_mul_mat(ctx, w, x); // [out, T, ne2, ne3]: batch axes are kept
        gemm(y);
        if (auto * b = bias(prefix)) y = ggml_add(ctx, y, b);
        return y;
    }
    ggml_tensor * mlp(ggml_tensor * x, const std::string & prefix) const {
        return linear(ggml_gelu(ctx, linear(x, prefix + ".fc1")), prefix + ".fc2");
    }
    ggml_tensor * layerscale(ggml_tensor * x, const std::string & prefix) const {
        return ggml_mul(ctx, x, find(prefix + ".gamma"));
    }

    // ---- attention -------------------------------------------------------

    // K/V enter the pool in the cache dtype, then in the pool storage type.
    // `pool` selects the storage type (the prefix step attends the fresh K/V
    // directly); a streaming step only needs the cache dtype, the pool write
    // converts on the way in.
    ggml_tensor * to_kv(ggml_tensor * x, bool pool = true) const {
        if (kv == GGML_TYPE_F32) return x;
        auto * c = kv == GGML_TYPE_BF16 ? ggml_cast(ctx, x, GGML_TYPE_BF16) : x;
        if (!pool) return c;
        const ggml_type pt = pool_type(kv, st->f16_pool);
        return c->type == pt ? c : ggml_cast(ctx, c, pt);
    }
    // The query takes the cache dtype before attention (the Python engine casts
    // it to the cache dtype as well); flash-attention needs F32 Q, except for
    // the exact kernel, which takes the bf16 query directly (bf16 -> F32 is
    // exact, so the F16 rounding of Q in that kernel is unchanged).
    ggml_tensor * rounded(ggml_tensor * x, bool exact = false) const {
        if (kv == GGML_TYPE_F32) return x;
        auto * c = ggml_cast(ctx, x, kv);
        if (exact && kv == GGML_TYPE_BF16 && lingbot_exact_attn_active()) return c;
        return ggml_cast(ctx, c, GGML_TYPE_F32);
    }

    // [head_dim, T, heads, B] q/k/v -> F32 [dim, T, 1, B]. `rows` (I32, [n, 1])
    // makes every head attend to the listed K/V rows instead of all of them.
    // `exact` names the node for the F32-accumulating attention kernel of the
    // CUDA backend (the ggml MMA kernel accumulates P*V in F16, which drifts
    // the pose over long K/V); other backends compute it with ggml.
    ggml_tensor * attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask,
                         int64_t T, int64_t B, const attn_shape & s, ggml_tensor * rows = nullptr,
                         bool exact = false) const {
        auto * o = rows ? ggml_flash_attn_ext_rows(ctx, rounded(q, exact), k, v, mask, rows, kScale, 0.0f, 0.0f)
                        : ggml_flash_attn_ext(ctx, rounded(q, exact), k, v, mask, kScale, 0.0f, 0.0f);
        if (exact) ggml_set_name(o, "exact_attn");
        // v1.1.1 flash-attn output is already [head_dim, heads, T, B] (SDPA permute(0, 2, 1, 3))
        // and contiguous, so [dim, T, 1, B] is a plain reshape.
        return ggml_reshape_4d(ctx, o, s.dim, T, 1, B);
    }

    // qkv [3*dim, T, B] (contiguous, [q heads | k heads | v heads] along the
    // channel axis) -> q, k, v [head_dim, T, heads, B] head-major views.
    qkv_split split_qkv(ggml_tensor * x, const attn_shape & s) const {
        const int64_t T = x->ne[1], B = x->ne[2] * x->ne[3];
        if (ggml_nelements(x) != 3 * s.dim * T * B) return fail("qkv projection shape"), qkv_split{};
        if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x); // views need one dense token-major block
        // ggml v1.1.1 permute: axis i of `a` lands on axis p_i of the result.
        auto * m = ggml_permute(ctx, ggml_reshape_4d(ctx, x, s.head_dim, s.heads, 3, T * B), 0, 2, 3, 1);
        qkv_split r{};
        ggml_tensor ** out[3] = { &r.q, &r.k, &r.v };
        for (int j = 0; j < 3; ++j) {
            *out[j] = ggml_view_4d(ctx, m, s.head_dim, T, s.heads, B, m->nb[1], m->nb[2], T * m->nb[1],
                                   j * s.heads * s.head_dim * sizeof(float));
        }
        return r;
    }

    // x [head_dim, T, heads, B] (any strides), paired tables [head_dim, T] (see
    // stream_state): channel c and c + head_dim/2 share one angle, so the
    // rotation is x * cos + cat(x2, x1) * sin_pair, four kernels instead of
    // the nine of the explicit form and bit-identical to it.
    ggml_tensor * rotate_half(ggml_tensor * x, ggml_tensor * cos_t, ggml_tensor * sin_t,
                              int64_t T, int64_t B) const {
        auto * x1 = ggml_view_4d(ctx, x, kHalf, T, kHeads, B, x->nb[1], x->nb[2], x->nb[3], 0);
        auto * x2 = ggml_view_4d(ctx, x, kHalf, T, kHeads, B, x->nb[1], x->nb[2], x->nb[3],
                                 kHalf * sizeof(float));
        auto * sw = ggml_concat(ctx, x2, x1, 0);
        return ggml_add(ctx, ggml_mul(ctx, x, cos_t), ggml_mul(ctx, sw, sin_t));
    }

    // SelfAttention.apply_rope: only the trailing patch tokens are rotated. The
    // head view is materialised: the contiguous concat kernel is much faster
    // than the strided one, more than the copy costs.
    ggml_tensor * encoder_rope(ggml_tensor * x, int64_t B) const {
        const int64_t P = st->patches;
        auto * head = ggml_cont(ctx, ggml_view_4d(ctx, x, kHeadDim, kSpecial, kHeads, B,
                                                  x->nb[1], x->nb[2], x->nb[3], 0));
        auto * patch = ggml_view_4d(ctx, x, kHeadDim, P, kHeads, B,
                                    x->nb[1], x->nb[2], x->nb[3], kSpecial * x->nb[1]);
        return ggml_concat(ctx, head, rotate_half(patch, st->enc_cos, st->enc_sin, P, B), 1);
    }

    // ---- encoder --------------------------------------------------------

    // [C, w*h, B] -> conv layout [w, h, C, B] (PyTorch permute(0, 2, 1) reshape).
    ggml_tensor * spatial(ggml_tensor * x, int64_t w, int64_t h, int64_t c, int64_t B) const {
        return ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, x, c, w, h, B), 2, 0, 1, 3));
    }
    // ggml v1.1.1 permute: axis i of `a` lands on axis p_i of the result.
    // conv layout [w, h, C, B] -> [C, w, h, B] -> [C, w*h, B]: the token index
    // is h * width + w (flatten(2).transpose(1, 2)), so h must be the slow axis.
    ggml_tensor * tokens_from_conv(ggml_tensor * x, int64_t w, int64_t h, int64_t c, int64_t B) const {
        return ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)), c, w * h, B);
    }

    ggml_tensor * conv2d(ggml_tensor * x, const std::string & prefix, int stride, int pad) const {
        auto * w = find(prefix + ".weight");
        x = ggml_conv_2d_direct(ctx, w, x, stride, stride, pad, pad, 1, 1);
        if (auto * b = bias(prefix)) x = ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, w->ne[3], 1));
        return x;
    }
    // ConvTranspose2d(cin, cout, k, stride k, no padding) is a 1x1 conv with the
    // [cin, cout*k*k] weight (derived at load) followed by a pixel shuffle: the
    // generic ggml transposed-convolution kernel is two orders of magnitude
    // slower than the GEMM plus two copies.
    ggml_tensor * resize_shuffle(ggml_tensor * x, const std::string & prefix) const {
        auto * w = find(prefix + ".weight");            // [k, k, cout, cin] ggml conv kernel layout
        auto * m = find(prefix + ".weight.shuffle");   // [cin, cout*k*k]
        const int64_t k = w->ne[0], cout = w->ne[2], W = x->ne[0], H = x->ne[1], N = x->ne[3];
        auto * t = ggml_mul_mat(ctx, m, tokens_from_conv(x, W, H, w->ne[3], N)); // [cout*k*k, W*H, N]
        gemm(t);
        // ggml v1.1.1 mul_mat -> [M, N, B]: memory (frame, y, x, co, ry, rx) with
        // r = co*k*k + ry*k + rx. The conv layout [W*k, H*k, cout, N] is
        // (frame, co, y, ry, x, rx): two middle-axis transposes.
        t = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, t, k * k, cout, W * H, N), 0, 2, 1, 3)); // (frame, co, y, x, ry, rx)
        t = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, t, k, k, W, H * cout * N), 0, 2, 1, 3)); // (frame, co, y, ry, x, rx)
        x = ggml_reshape_4d(ctx, t, W * k, H * k, cout, N);
        if (auto * b = bias(prefix)) x = ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, cout, 1));
        return x;
    }

    // camera_token / register_token [C, tokens, first-frame|stream-frame, 1]:
    // the first frame of the prefix uses row 0, everything else row 1.
    // Result [C, n, 1, frames] in [C, T, 1, B] token layout.
    ggml_tensor * special_tokens(const char * name, int n) const {
        auto * t = find(name);
        auto * row0 = ggml_view_4d(ctx, t, kDim, n, 1, 1, t->nb[1], t->nb[2], t->nb[3], 0);
        auto * row1 = ggml_view_4d(ctx, t, kDim, n, 1, 1, t->nb[1], t->nb[2], t->nb[3], t->nb[2]);
        if (count != 0) return ggml_repeat_4d(ctx, row1, kDim, n, 1, frames);
        if (frames == 1) return ggml_repeat_4d(ctx, row0, kDim, n, 1, 1);
        // [row0 | row1 ...]: concat along the batch axis after widening each row.
        auto * first = ggml_repeat_4d(ctx, row0, kDim, n, 1, 1);
        auto * rest = ggml_repeat_4d(ctx, row1, kDim, n, 1, frames - 1);
        return ggml_concat(ctx, first, rest, 3);
    }

    ggml_tensor * dino_block(ggml_tensor * x, int i) const {
        const std::string p = "aggregator.patch_embed.blocks." + std::to_string(i);
        auto * h = norm(x, p + ".norm1");
        auto s = split_qkv(linear(h, p + ".attn.qkv"), kAgg);
        auto * q = encoder_rope(s.q, frames);
        auto * k = encoder_rope(s.k, frames);
        auto * o = attend(q, k, s.v, nullptr, kSpecial + st->patches, frames, kAgg);
        x = ggml_add(ctx, x, layerscale(linear(o, p + ".attn.proj"), p + ".ls1"));
        return ggml_add(ctx, x, layerscale(mlp(norm(x, p + ".norm2"), p + ".mlp"), p + ".ls2"));
    }

    // Aggregator.embed: ImageNet normalisation, patch embedding, DINOv3
    // blocks, final norm on the patch tokens, then [camera | registers | patches].
    ggml_tensor * embed(ggml_tensor * images) const {
        const int64_t N = frames, P = st->patches;
        auto * x = ggml_div(ctx, ggml_sub(ctx, images, ggml_reshape_4d(ctx, st->mean, 1, 1, 3, 1)),
                            ggml_reshape_4d(ctx, st->std, 1, 1, 3, 1));
        x = conv2d(x, "aggregator.patch_embed.patch_embed.proj", kPatch, 0);
        x = tokens_from_conv(x, st->pp_w, st->pp_h, kDim, N); // PatchEmbed has no norm
        // [cls_token + 0 * mask_token | four storage tokens | patches], as prepare_tokens_with_masks.
        auto * head = ggml_concat(ctx, ggml_repeat_4d(ctx, find("aggregator.patch_embed.cls_token"), kDim, 1, 1, N),
                                  ggml_repeat_4d(ctx, find("aggregator.patch_embed.storage_tokens"), kDim, 4, 1, N), 1);
        x = ggml_concat(ctx, head, ggml_reshape_4d(ctx, x, kDim, P, 1, N), 1);
        for (int i = 0; i < kLayers; ++i) x = dino_block(x, i);
        x = norm(x, "aggregator.patch_embed.norm");
        auto * patches = ggml_cont(ctx, ggml_view_4d(ctx, x, kDim, P, 1, N, x->nb[1], x->nb[2], x->nb[3], kSpecial * x->nb[1]));
        auto * tokens = ggml_concat(ctx, special_tokens("aggregator.camera_token", 1),
                                    special_tokens("aggregator.register_token", 4), 1);
        return ggml_concat(ctx, tokens, patches, 1);
    }

    // ---- frame-local and global blocks ----------------------------------

    // The exposed keys of a streaming step: the bucket-aligned prefix of the
    // pool (CUDA) or the dense visible prefix (other backends). The rows in
    // [visible, bucket) are cut off by the additive mask, so the graph shape
    // never changes and a captured CUDA graph replays.
    ggml_tensor * pool_prefix(ggml_tensor * pool) const {
        return ggml_view_4d(ctx, pool, kHeadDim, st->bucket ? st->bucket : st->visible, kHeads, 1,
                            pool->nb[1], pool->nb[2], pool->nb[3], 0);
    }

    // Layer view of the fused K/V pool [head_dim, kv_total, heads*layers]: the
    // pool is one tensor per K and V, so the special move below is a single
    // gather/scatter over every layer instead of one node pair per layer.
    ggml_tensor * pool_layer(ggml_tensor * pool, int layer) const {
        return ggml_view_4d(ctx, pool, kHeadDim, st->kv_total, kHeads, 1,
                            pool->nb[1], pool->nb[2], pool->nb[2] * kHeads,
                            layer * kHeads * pool->nb[2]);
    }

    // The additive mask of the bucketed streaming attention: the persistent
    // 1-D row viewed as [bucket, 1] (the CUDA kernels broadcast it over the
    // queries; the exact kernel reads the same row).
    ggml_tensor * pool_mask_view() const {
        auto * row = ggml_view_1d(ctx, st->pool_mask, st->bucket, 0);
        return ggml_reshape_2d(ctx, row, st->bucket, 1);
    }

    ggml_tensor * frame_block(ggml_tensor * x, int i) const {
        const std::string p = "aggregator.frame_blocks." + std::to_string(i);
        const int64_t N = frames, T = kSpecial + st->patches;
        auto * h = norm(x, p + ".norm1");
        auto s = split_qkv(linear(h, p + ".attn.qkv"), kAgg);
        auto * q = rotate_half(norm(s.q, p + ".attn.q_norm"), st->frame_cos, st->frame_sin, T, N);
        auto * k = rotate_half(norm(s.k, p + ".attn.k_norm"), st->frame_cos, st->frame_sin, T, N);
        auto * o = attend(q, k, s.v, nullptr, T, N, kAgg);
        x = ggml_add(ctx, x, layerscale(linear(o, p + ".attn.proj"), p + ".ls1"));
        return ggml_add(ctx, x, layerscale(mlp(norm(x, p + ".norm2"), p + ".mlp"), p + ".ls2"));
    }

    // Fill-up phase: the patch page of frame `count` starts where the
    // special tokens of the older frames sit, so they move one page down
    // first. The ranges overlap, hence the copy through a scratch tensor.
    // st->special_at is already the post-shift position of the region.
    //
    // CUDA graphs: the view offsets of that cpy are baked into the cached
    // step graph while special_at advances every step, so a replayed shift
    // would read stale rows and corrupt the special tokens (and with them
    // every pose and depth value downstream). The move therefore runs through
    // index tensors - gather, then scatter - with the per-step offsets in the
    // index contents (model::online) and rows past the live region copying in
    // place. The node set never changes, so the cached graph replays. The
    // fused pool keeps the whole move at one gather/scatter pair per K and V.
    void shift_specials() const {
        if (st->cuda_graphs) {
            ggml_tensor * pools[2] = { st->pool_k, st->pool_v };
            for (ggml_tensor * pool : pools) {
                auto * gathered = ggml_get_rows(ctx, pool, st->idx_shift_src);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, pool, gathered, st->idx_shift_dst));
            }
            return;
        }
        const int64_t rows = static_cast<int64_t>(count) * kSpecial;
        const int64_t P = st->patches;
        for (int layer = 0; layer < kLayers; ++layer) {
            ggml_tensor * pools[2] = { st->pool_k, st->pool_v };
            for (ggml_tensor * fused : pools) {
                ggml_tensor * pool = pool_layer(fused, layer);
                auto * from = ggml_view_4d(ctx, pool, kHeadDim, rows, kHeads, 1,
                                          pool->nb[1], pool->nb[2], pool->nb[3], (st->special_at - P) * pool->nb[1]);
                auto * to = ggml_view_4d(ctx, pool, kHeadDim, rows, kHeads, 1,
                                         pool->nb[1], pool->nb[2], pool->nb[3], st->special_at * pool->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, from), to));
            }
        }
    }

    // Copy the K/V (pool storage type) of packed frame `f` (0..frames-1) of this
    // step into the patch page and the chronological special slots of frame
    // `count + f`. Expanded right away so the copy precedes the attention that
    // reads the pool. On CUDA the copy runs through ggml_set_rows: the pool and
    // the index tensors keep their addresses and only the index contents
    // change per step, which is what lets a captured CUDA graph replay (the
    // per-slot views below change their address with every step).
    void write_pool(int layer, ggml_tensor * k, ggml_tensor * v, int64_t f) const {
        const int64_t P = st->patches;
        const int64_t page = st->slot(count + f);
        const int64_t special_at = st->special_at + (count + f) * kSpecial;
        ggml_tensor * pools[2][2] = { { pool_layer(st->pool_k, layer), pool_layer(st->pool_v, layer) }, { k, v } };
        if (st->cuda_graphs && count != 0) {
            const int64_t from_at[2] = { f * P, frames * P + f * kSpecial };
            const int64_t widths[2] = { P, kSpecial };
            ggml_tensor * idx[2] = { st->idx_page, st->idx_special };
            for (int b = 0; b < 2; ++b) {
                ggml_tensor * pool = pools[0][b];
                ggml_tensor * src = pools[1][b];
                for (int part = 0; part < 2; ++part) {
                    auto * from = ggml_view_4d(ctx, src, kHeadDim, widths[part], kHeads, 1,
                                              src->nb[1], src->nb[2], src->nb[3], from_at[part] * src->nb[1]);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, pool, from, idx[part]));
                }
            }
            (void) page;          // carried by the idx_page contents
            (void) special_at;    // carried by the idx_special contents
            return;
        }
        for (int b = 0; b < 2; ++b) {
            ggml_tensor * pool = pools[0][b];
            ggml_tensor * src = pools[1][b];
            // Packed layout: patches of frame f start at f * P, its specials at frames * P + f * 5.
            const int64_t from_at[2] = { f * P, frames * P + f * kSpecial };
            // Pool layout: [pages | specials], see stream_state.
            const int64_t to_at[2] = { page * P, special_at };
            const int64_t widths[2] = { P, kSpecial };
            for (int part = 0; part < 2; ++part) {
                auto * from = ggml_view_4d(ctx, src, kHeadDim, widths[part], kHeads, 1,
                                          src->nb[1], src->nb[2], src->nb[3], from_at[part] * src->nb[1]);
                auto * to = ggml_view_4d(ctx, pool, kHeadDim, widths[part], kHeads, 1,
                                         pool->nb[1], pool->nb[2], pool->nb[3], to_at[part] * pool->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, from, to));
            }
        }
    }

    // pack_tokens(frame_tokens, 5): [patches of every frame | specials of every
    // frame], frame-major inside each part -> [C, T, 1, 1].
    ggml_tensor * pack(ggml_tensor * frame) const {
        const int64_t N = frames, P = st->patches;
        auto * patches = ggml_cont(ctx, ggml_view_4d(ctx, frame, kDim, P, 1, N,
            frame->nb[1], frame->nb[2], frame->nb[3], kSpecial * frame->nb[1]));
        auto * specials = ggml_cont(ctx, ggml_view_4d(ctx, frame, kDim, kSpecial, 1, N,
            frame->nb[1], frame->nb[2], frame->nb[3], 0));
        return ggml_concat(ctx, ggml_reshape_4d(ctx, patches, kDim, P * N, 1, 1),
                           ggml_reshape_4d(ctx, specials, kDim, kSpecial * N, 1, 1), 1);
    }
    // unpack_tokens(x, frames, patches, 5) -> [specials | patches] [C, T, 1, N].
    ggml_tensor * unpack(ggml_tensor * x) const {
        const int64_t N = frames, P = st->patches;
        auto * patches = ggml_reshape_4d(ctx, ggml_view_4d(ctx, x, kDim, P * N, 1, 1,
            x->nb[1], x->nb[2], x->nb[3], 0), kDim, P, 1, N);
        auto * specials = ggml_reshape_4d(ctx, ggml_view_4d(ctx, x, kDim, kSpecial * N, 1, 1,
            x->nb[1], x->nb[2], x->nb[3], P * N * x->nb[1]), kDim, kSpecial, 1, N);
        return ggml_concat(ctx, specials, patches, 1);
    }

    ggml_tensor * global_block(ggml_tensor * frame, int i) const {
        const std::string p = "aggregator.global_blocks." + std::to_string(i);
        const int64_t N = frames, T = (kSpecial + st->patches) * N;
        auto * packed = pack(frame);
        auto * h = norm(packed, p + ".norm1");
        auto s = split_qkv(linear(h, p + ".attn.qkv"), kAgg);
        // The 3D phases are built in pair order (even, odd) per head, so the
        // projections were permuted at load to make rotate_half apply them.
        const bool prefix = count == 0;
        auto * q = rotate_half(norm(s.q, p + ".attn.q_norm"), prefix ? st->prefix_cos : st->rope_cos,
                               prefix ? st->prefix_sin : st->rope_sin, T, 1);
        auto * k = rotate_half(norm(s.k, p + ".attn.k_norm"), prefix ? st->prefix_cos : st->rope_cos,
                               prefix ? st->prefix_sin : st->rope_sin, T, 1);
        k = to_kv(k, prefix);
        auto * v = to_kv(s.v, prefix);
        // The streaming CUDA graph keeps the shift nodes unconditionally (a
        // constant node set is what replays); the index contents decide
        // whether rows move or copy in place. The other backends only pay
        // for it while the fill-up move is real. One move covers every
        // layer's pool, so it runs once, before the first write_pool.
        if (i == 0 && (st->shift || (st->cuda_graphs && count != 0))) shift_specials(); // before the page of this frame overwrites their rows
        for (int f = 0; f < N; ++f) write_pool(i, k, v, f);
        ggml_tensor * o;
        if (prefix) {
            o = attend(q, k, v, nullptr, T, 1, kAgg, nullptr, true);
        } else if (st->cuda_graphs) {
            // PagedKVCache.begin() with a bucket-aligned extent: the rows in
            // [visible, bucket) are masked out, so the graph shape never
            // changes.
            o = attend(q, pool_prefix(pool_layer(st->pool_k, i)), pool_prefix(pool_layer(st->pool_v, i)),
                       pool_mask_view(), T, 1, kAgg, nullptr, true);
        } else {
            // PagedKVCache.begin(): only the keys exposed by the host take part,
            // a dense prefix of the pool.
            o = attend(q, pool_prefix(pool_layer(st->pool_k, i)), pool_prefix(pool_layer(st->pool_v, i)), nullptr, T, 1, kAgg, nullptr, true);
        }
        auto * y = ggml_add(ctx, packed, layerscale(linear(o, p + ".attn.proj"), p + ".ls1"));
        y = ggml_add(ctx, y, layerscale(mlp(norm(y, p + ".norm2"), p + ".mlp"), p + ".ls2"));
        // Debug snapshot of the first global block: the paged attention alone.
        if (dump && i == 0) { snap("q0", q); snap("attn0", o); }
        return unpack(y);
    }

    // ---- camera head ----------------------------------------------------

    // One CameraBlock over the chronological bank of [committed | current] frames.
    // Every (iteration, layer) bank is read through its prefix of written rows
    // ([head_dim, count + frames, heads], F32, no cache cast: the heads run
    // outside autocast); nothing after the prefix exists yet, so no mask is
    // needed. On CUDA the read covers the whole bank and the additive mask
    // (bank_mask) cuts the unwritten rows, so the shape never changes and a
    // captured CUDA graph replays; the fresh row lands through ggml_set_rows.
    ggml_tensor * camera_block(ggml_tensor * x, int layer, int iteration) const {
        const std::string p = "camera_head.trunk." + std::to_string(layer);
        const int64_t N = frames;
        x = ggml_reshape_4d(ctx, x, kCam.dim, N, 1, 1);
        auto * h = norm(x, p + ".norm1");
        auto s = split_qkv(linear(h, p + ".attn.qkv"), kCam);
        ggml_tensor * bank[2] = { st->bank_k[iteration * kCameraDepth + layer], st->bank_v[iteration * kCameraDepth + layer] };
        ggml_tensor * src[2] = { s.k, s.v };
        ggml_tensor * mk = nullptr;
        if (st->cuda_graphs && count != 0) {
            // The whole bank is attended; the unwritten rows are masked out,
            // so the shape never changes.
            for (int b = 0; b < 2; ++b) {
                auto * from = ggml_view_4d(ctx, src[b], kCam.head_dim, N, kCam.heads, 1, src[b]->nb[1], src[b]->nb[2], src[b]->nb[3], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, bank[b], from, st->idx_bank));
            }
            mk = ggml_reshape_2d(ctx, st->bank_mask, st->max_frames, 1);
        } else {
            for (int b = 0; b < 2; ++b) {
                auto * from = ggml_view_4d(ctx, src[b], kCam.head_dim, N, kCam.heads, 1, src[b]->nb[1], src[b]->nb[2], src[b]->nb[3], 0);
                auto * to = ggml_view_4d(ctx, bank[b], kCam.head_dim, N, kCam.heads, 1,
                                         bank[b]->nb[1], bank[b]->nb[2], bank[b]->nb[3], count * bank[b]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, from, to));
                bank[b] = ggml_view_4d(ctx, bank[b], kCam.head_dim, count + N, kCam.heads, 1, bank[b]->nb[1], bank[b]->nb[2], bank[b]->nb[3], 0);
            }
        }
        auto * o = ggml_flash_attn_ext(ctx, s.q, bank[0], bank[1], mk, kCamScale, 0.0f, 0.0f);
        o = ggml_reshape_4d(ctx, ggml_cont(ctx, o), kCam.dim, N, 1, 1);
        x = ggml_add(ctx, x, layerscale(linear(o, p + ".attn.proj"), p + ".ls1"));
        return ggml_add(ctx, x, layerscale(mlp(norm(x, p + ".norm2"), p + ".mlp"), p + ".ls2"));
    }

    // tokens are the camera token of every frame: [frames, 2048].
    ggml_tensor * camera_head(ggml_tensor * features) const {
        const int64_t N = frames;
        auto * cam = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_view_4d(ctx, features, 2 * kDim, 1, N, 1,
            features->nb[1], features->nb[2], features->nb[3], 0)), 2 * kDim, N);
        auto * tokens = norm(cam, "camera_head.token_norm");
        ggml_tensor * prediction = nullptr;
        for (int it = 0; it < kCameraIters && !failed(); ++it) {
            ggml_tensor * cond = prediction;
            if (!cond) {
                cond = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, find("camera_head.empty_pose_tokens"), 9, N, 1, 1), 9, N);
            }
            auto * mod = linear(ggml_silu(ctx, linear(cond, "camera_head.embed_pose")),
                                "camera_head.poseLN_modulation.1"); // [6144, N]
            const size_t nb1 = mod->nb[1];
            // mod [6144, N] = [shift | scale | gate] along the channel axis.
            auto * shift = ggml_view_4d(ctx, mod, 2 * kDim, N, 1, 1, nb1, mod->nb[2], mod->nb[3], 0);
            auto * scale = ggml_view_4d(ctx, mod, 2 * kDim, N, 1, 1, nb1, mod->nb[2], mod->nb[3], 2 * kDim * sizeof(float));
            auto * gate = ggml_view_4d(ctx, mod, 2 * kDim, N, 1, 1, nb1, mod->nb[2], mod->nb[3], 4 * kDim * sizeof(float));
            auto * an = ggml_norm(ctx, tokens, 1e-6f);
            mod = ggml_add(ctx, ggml_mul(ctx, gate,
                    ggml_add(ctx, ggml_mul(ctx, an, ggml_add(ctx, scale, st->one)), shift)), tokens);
            for (int l = 0; l < kCameraDepth; ++l) mod = camera_block(mod, l, it);
            auto * delta = mlp(norm(mod, "camera_head.trunk_norm"), "camera_head.pose_branch");
            prediction = prediction ? ggml_add(ctx, prediction, delta) : delta;
        }
        return prediction;
    }

    // activate_pose(fl_act="relu"): the last two rows are the two fov values.
    ggml_tensor * activate_pose(ggml_tensor * x) const {
        auto * head = ggml_cont(ctx, ggml_view_4d(ctx, x, 7, x->ne[1], 1, 1, x->nb[1], x->nb[2], x->nb[3], 0));
        auto * fov = ggml_cont(ctx, ggml_view_4d(ctx, x, 2, x->ne[1], 1, 1, x->nb[1], x->nb[2], x->nb[3], 7 * x->nb[0]));
        return ggml_concat(ctx, head, ggml_relu(ctx, fov), 0);
    }

    // ---- depth head -----------------------------------------------------

    // Channel slice of conv layout [W, H, C, N] -> [W*H, N]. The view keeps w as
    // the fastest axis (a unit axis 0 is re-ordered by ggml_cont), so the flat
    // pixel index is h * width + w as in PyTorch's NCHW.
    ggml_tensor * channel(ggml_tensor * x, int c) const {
        auto * v = ggml_view_4d(ctx, x, st->width, st->height, 1, frames, x->nb[1], x->nb[2], x->nb[3], c * x->nb[2]);
        return ggml_reshape_2d(ctx, ggml_cont(ctx, v), st->width * st->height, frames);
    }

    bool depth_head(ggml_tensor * const * features, ggml_tensor * images) {
        const int64_t N = frames;
        (void) images;
        std::vector<ggml_tensor *> out(4);
        for (int i = 0; i < 4; ++i) {
            auto * f = features[i];
            auto * x = norm(ggml_cont(ctx, ggml_view_4d(ctx, f, 2 * kDim, st->patches, N, 1,
                f->nb[1], f->nb[2], f->nb[3], kSpecial * f->nb[1])), "depth_head.norm");
            x = spatial(x, st->pp_w, st->pp_h, 2 * kDim, N);
            x = conv2d(x, "depth_head.projects." + std::to_string(i), 1, 0);
            if (!x) return false;
            x = ggml_add(ctx, x, st->pos[i]); // _apply_pos_embed(ratio 0.1), before the resize
            if (i == 0) x = resize_shuffle(x, "depth_head.resize_layers.0");
            else if (i == 1) x = resize_shuffle(x, "depth_head.resize_layers.1");
            else if (i == 3) x = conv2d(x, "depth_head.resize_layers.3", 2, 1);
            if (!x) return false;
            out[i] = x;
        }
        std::vector<ggml_tensor *> rn(4);
        for (int i = 0; i < 4; ++i) {
            rn[i] = conv2d(out[i], "depth_head.scratch.layer" + std::to_string(i + 1) + "_rn", 1, 1);
            if (!rn[i]) return false;
        }
        auto fuse = [&](int idx, ggml_tensor * coarse, ggml_tensor * skip, int64_t tw, int64_t th) -> ggml_tensor * {
            const std::string p = "depth_head.scratch.refinenet" + std::to_string(idx + 1);
            auto * y = coarse;
            if (skip) {
                auto * r1 = residual_conv(skip, p + ".resConfUnit1");
                if (!r1) return nullptr;
                y = ggml_add(ctx, y, r1);
            }
            auto * r2 = residual_conv(y, p + ".resConfUnit2");
            if (!r2) return nullptr;
            y = ggml_interpolate(ctx, r2, tw, th, r2->ne[2], r2->ne[3],
                (ggml_scale_mode) (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS));
            return conv2d(y, p + ".out_conv", 1, 0);
        };
        auto * y = fuse(3, rn[3], nullptr, rn[2]->ne[0], rn[2]->ne[1]);
        if (!y) return false;
        y = fuse(2, y, rn[2], rn[1]->ne[0], rn[1]->ne[1]);
        if (!y) return false;
        y = fuse(1, y, rn[1], rn[0]->ne[0], rn[0]->ne[1]);
        if (!y) return false;
        y = fuse(0, y, rn[0], y->ne[0] * 2, y->ne[1] * 2);
        if (!y) return false;
        y = conv2d(y, "depth_head.scratch.output_conv1", 1, 1);
        if (!y) return false;
        y = ggml_interpolate(ctx, y, st->width, st->height, y->ne[2], N,
            (ggml_scale_mode) (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS));
        y = ggml_add(ctx, y, st->pos_out);
        y = conv2d(y, "depth_head.scratch.output_conv2.0", 1, 1);
        if (!y) return false;
        y = conv2d(ggml_relu(ctx, y), "depth_head.scratch.output_conv2.2", 1, 0);
        if (!y) return false;
        depth = ggml_exp(ctx, channel(y, 0));
        depth_conf = ggml_add(ctx, ggml_exp(ctx, channel(y, 1)), st->one);
        return true;
    }

    // ResidualConvUnit: relu(inplace) is shared by the skip path.
    ggml_tensor * residual_conv(ggml_tensor * x, const std::string & prefix) const {
        x = ggml_relu(ctx, x);
        auto * orig = x;
        x = conv2d(x, prefix + ".conv1", 1, 1);
        if (!x) return nullptr;
        x = conv2d(ggml_relu(ctx, x), prefix + ".conv2", 1, 1);
        if (!x) return nullptr;
        return ggml_add(ctx, x, orig);
    }

    // ---- stream step ----------------------------------------------------

    bool build() {
        const int64_t N = frames;
        auto * images = ggml_view_4d(ctx, st->input, st->width, st->height, 3, N,
                                     st->input->nb[1], st->input->nb[2], st->input->nb[3], 0);
        ggml_tensor * x = embed(images);
        if (dump) snap("embed", x);
        ggml_tensor * features[4] = {};
        const int needed[4] = {4, 11, 17, 23};
        for (int i = 0; i < kLayers && !failed(); ++i) {
            ggml_tensor * frame = frame_block(x, i);
            x = global_block(frame, i);
            for (int k = 0; k < 4; ++k) {
                if (needed[k] == i) features[k] = ggml_concat(ctx, frame, x, 0);
            }
            if (dump && (i == 0 || i == 11 || i + 1 == kLayers)) {
                snap("frame" + std::to_string(i), frame);
                snap("tokens" + std::to_string(i), x);
            }
        }
        if (failed()) return false;
        ggml_tensor * pose = camera_head(features[3]);
        if (failed()) return false;
        if (dump) snap("pose", pose);
        if (!depth_head(features, images)) return false;
        pose_enc = activate_pose(pose);
        // Flagged as outputs so the allocator never recycles their memory before readback.
        for (ggml_tensor * t : { pose_enc, depth, depth_conf }) {
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
        return !failed();
    }
};

// ---- host-side positional tables ----------------------------------------

constexpr float kTwoPi = 6.283185307179586f; // 2 * math.pi as a Python scalar

// RopePositionEmbedding of the encoder (fp32, normalize "max"): channels
// [y16 | x16] per patch centre, (c + 0.5) / max(H, W) scaled to [-1, 1).
void encoder_rope_tables(const std::vector<float> & periods, int pp_w, int pp_h,
                         std::vector<float> & cos_t, std::vector<float> & sin_t) {
    const int P = pp_w * pp_h;
    cos_t.assign(static_cast<size_t>(kHalf) * P, 0.0f);
    sin_t.assign(static_cast<size_t>(kHalf) * P, 0.0f);
    const float maxf = static_cast<float>(std::max(pp_h, pp_w));
    for (int p = 0; p < P; ++p) {
        const float cy = 2.0f * ((static_cast<float>(p / pp_w) + 0.5f) / maxf) - 1.0f;
        const float cx = 2.0f * ((static_cast<float>(p % pp_w) + 0.5f) / maxf) - 1.0f;
        const size_t base = static_cast<size_t>(kHalf) * p;
        for (int j = 0; j < 16; ++j) {
            const float ay = (kTwoPi * cy) / periods[j];
            const float ax = (kTwoPi * cx) / periods[j];
            cos_t[j + base] = std::cos(ay);          sin_t[j + base] = std::sin(ay);
            cos_t[j + 16 + base] = std::cos(ax);     sin_t[j + 16 + base] = std::sin(ax);
        }
    }
}

// DinoV3RotaryPositionEmbedding2D (fp32, base 100): patch centres use the
// one-based PositionGetter coordinates; the five special tokens at (0, 0)
// are left unrotated (cos 1, sin 0).
void frame_rope_tables(int pp_w, int pp_h, std::vector<float> & cos_t, std::vector<float> & sin_t) {
    const int P = pp_w * pp_h, T = kSpecial + P;
    cos_t.assign(static_cast<size_t>(kHalf) * T, 1.0f);
    sin_t.assign(static_cast<size_t>(kHalf) * T, 0.0f);
    const float maxf = static_cast<float>(std::max(pp_h, pp_w)); // positions.amax
    for (int p = 0; p < P; ++p) {
        const float cy = 2.0f * ((static_cast<float>(p / pp_w + 1) - 0.5f) / maxf) - 1.0f;
        const float cx = 2.0f * ((static_cast<float>(p % pp_w + 1) - 0.5f) / maxf) - 1.0f;
        const size_t base = static_cast<size_t>(kHalf) * (kSpecial + p);
        for (int j = 0; j < 16; ++j) {
            const float period = std::pow(100.0f, (2.0f * j) / 32.0f);
            const float ay = (kTwoPi * cy) / period;
            const float ax = (kTwoPi * cx) / period;
            cos_t[j + base] = std::cos(ay);          sin_t[j + base] = std::sin(ay);
            cos_t[j + 16 + base] = std::cos(ax);     sin_t[j + 16 + base] = std::sin(ax);
        }
    }
}

// WanRotaryPosEmbed (fhw 20/22/22, float64 phases, spatial "max") in the
// packed token order of pack_tokens: frame-major patches, then frame-major
// specials. apply_rotary_emb pairs adjacent channels (2c, 2c+1) with phase
// c, so channel c carries angle c (< 10 time, < 21 height, < 32 width); the
// global q/k projections are channel-permuted at load to make rotate_half
// apply exactly that pairing.
void rope3d_tables(int pp_w, int pp_h, int frames, int f_start,
                 std::vector<float> & cos_t, std::vector<float> & sin_t) {
    const int P = pp_w * pp_h, T = (kSpecial + P) * frames;
    cos_t.assign(static_cast<size_t>(kHalf) * T, 0.0f);
    sin_t.assign(static_cast<size_t>(kHalf) * T, 0.0f);
    double inv_t[10], inv_h[11], inv_w[11];
    for (int i = 0; i < 10; ++i) inv_t[i] = 1.0 / std::pow(10000.0, (2.0 * i) / 20.0);
    for (int i = 0; i < 11; ++i) {
        inv_h[i] = 1.0 / std::pow(10000.0, (2.0 * i) / 22.0);
        inv_w[i] = inv_h[i];
    }
    const double m = static_cast<double>(std::max(pp_h, pp_w));
    auto set = [&](int t, int c, double angle) {
        const size_t i = static_cast<size_t>(c) + static_cast<size_t>(kHalf) * t;
        cos_t[i] = static_cast<float>(std::cos(angle));
        sin_t[i] = static_cast<float>(std::sin(angle));
    };
    auto phases = [&](int t, double ft, double h, double w) {
        for (int i = 0; i < 10; ++i) set(t, i, ft * inv_t[i]);
        for (int i = 0; i < 11; ++i) { set(t, 10 + i, h * inv_h[i]); set(t, 21 + i, w * inv_w[i]); }
    };
    for (int f = 0; f < frames; ++f) {
        const double ft = static_cast<double>(f_start + f);
        for (int p = 0; p < P; ++p) {
            // "max": normalized patch centres without the special-token offset.
            const double cy = 2.0 * (static_cast<double>(p / pp_w) + 0.5) / m - 1.0;
            const double cx = 2.0 * (static_cast<double>(p % pp_w) + 0.5) / m - 1.0;
            phases(f * P + p, ft, cy, cx);
        }
        for (int s = 0; s < kSpecial; ++s) {
            // camera (f, 0, 0); registers (f, s, s)
            phases(frames * P + f * kSpecial + s, ft, static_cast<double>(s), static_cast<double>(s));
        }
    }
}

// cos_t/sin_t [32, T] -> the paired [64, T] tables of rotate_half: both
// channel halves carry the same cos, the lower half negates the sin.
void pair_rope_tables(const std::vector<float> & cos_t, const std::vector<float> & sin_t,
                       std::vector<float> & cos_p, std::vector<float> & sin_p) {
    const size_t T = cos_t.size() / kHalf;
    cos_p.assign(cos_t.size() * 2, 0.0f);
    sin_p.assign(sin_t.size() * 2, 0.0f);
    for (size_t t = 0; t < T; ++t) {
        for (int c = 0; c < kHalf; ++c) {
            const size_t i = static_cast<size_t>(c) + kHalf * t;
            cos_p[c + kHeadDim * t] = cos_t[i];
            cos_p[kHalf + c + kHeadDim * t] = cos_t[i];
            sin_p[c + kHeadDim * t] = -sin_t[i];
            sin_p[kHalf + c + kHeadDim * t] = sin_t[i];
        }
    }
}

// create_uv_grid + position_grid_to_embed (fp64 spans and omegas, fp32
// coordinates), laid out as GGML [w, h, c] and scaled by `ratio`.
void dpt_pos_table(int w, int h, int c, int image_w, int image_h, float ratio, std::vector<float> & out) {
    out.assign(static_cast<size_t>(w) * h * c, 0.0f);
    const double aspect = static_cast<double>(image_w) / image_h;
    const double diag = std::sqrt(aspect * aspect + 1.0);
    const double span_x = aspect / diag, span_y = 1.0 / diag;
    const double left = -span_x * (w - 1) / w, right = span_x * (w - 1) / w;
    const double top = -span_y * (h - 1) / h, bottom = span_y * (h - 1) / h;
    const float lf = static_cast<float>(left), rf = static_cast<float>(right);
    const float tf = static_cast<float>(top), bf = static_cast<float>(bottom);
    const float step_x = w > 1 ? static_cast<float>((static_cast<double>(rf) - lf) / (w - 1)) : 0.0f;
    const float step_y = h > 1 ? static_cast<float>((static_cast<double>(bf) - tf) / (h - 1)) : 0.0f;
    const int axis = c / 2, bands = c / 4;
    const size_t plane = static_cast<size_t>(w) * h;
    for (int y = 0; y < h; ++y) {
        const float py = tf + step_y * y;
        for (int x = 0; x < w; ++x) {
            const float px = lf + step_x * x;
            const size_t base = static_cast<size_t>(x) + static_cast<size_t>(w) * y;
            for (int j = 0; j < bands; ++j) {
                const double omega = 1.0 / std::pow(100.0, static_cast<double>(j) / bands);
                out[base + plane * j] = ratio * static_cast<float>(std::sin(static_cast<double>(px) * omega));
                out[base + plane * (j + bands)] = ratio * static_cast<float>(std::cos(static_cast<double>(px) * omega));
                out[base + plane * (j + axis)] = ratio * static_cast<float>(std::sin(static_cast<double>(py) * omega));
                out[base + plane * (j + axis + bands)] = ratio * static_cast<float>(std::cos(static_cast<double>(py) * omega));
            }
        }
    }
}

// ---- decode (lingbot_map2.utils.pose_enc) -------------------------------

// quat_to_mat (xyzw) + extri_intri intrinsics for one frame.
static void decode_frame(const float * enc, int frame, int height, int width, output & o) {
    o.frame = frame;
    o.height = height;
    o.width = width;
    o.pose_enc.assign(enc, enc + 9);
    const float i = enc[3], j = enc[4], k = enc[5], r = enc[6];
    const float two_s = 2.0f / (i * i + j * j + k * k + r * r);
    const float rot[9] = {
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r),     two_s * (i * k + j * r),
        two_s * (i * j + k * r),     1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r),     two_s * (j * k + i * r),     1 - two_s * (i * i + j * j),
    };
    o.c2w.assign(16, 0.0f);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) o.c2w[4 * y + x] = rot[3 * y + x];
        o.c2w[4 * y + 3] = enc[y];
    }
    o.c2w[15] = 1.0f;
    o.intrinsics = {
        (width / 2.0f) / std::tan(enc[8] / 2.0f),
        (height / 2.0f) / std::tan(enc[7] / 2.0f),
        width / 2.0f, height / 2.0f,
    };
}

static bool all_finite(const std::vector<float> & v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

// Host-side row conversion of a GGUF weight. The F32 traits leave to_float /
// from_float_ref NULL in ggml (no conversion needed), so that case is a memcpy.
static bool host_floats(const ggml_tensor * t, std::vector<float> & out) {
    if (!t->data) return false;
    const int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
    const int64_t n = t->ne[0] * rows;
    out.assign(static_cast<size_t>(n), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        const char * src = static_cast<const char *>(t->data) + static_cast<size_t>(row) * t->nb[1];
        float * dst = out.data() + row * t->ne[0];
        if (t->type == GGML_TYPE_F32) std::memcpy(dst, src, t->ne[0] * sizeof(float));
        else if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), dst, t->ne[0]);
        else if (t->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), dst, t->ne[0]);
        else return false;
    }
    return true;
}

static bool pack_floats(ggml_type type, const std::vector<float> & src, int64_t ne0, std::vector<char> & out) {
    const size_t nrows = src.size() / ne0;
    if (nrows * ne0 != src.size()) return false;
    out.resize(ggml_row_size(type, ne0) * nrows);
    for (size_t row = 0; row < nrows; ++row) {
        char * dst = out.data() + row * ggml_row_size(type, ne0);
        const float * s = src.data() + row * ne0;
        if (type == GGML_TYPE_F32) std::memcpy(dst, s, ne0 * sizeof(float));
        else if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(s, reinterpret_cast<ggml_fp16_t *>(dst), ne0);
        else if (type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row_ref(s, reinterpret_cast<ggml_bf16_t *>(dst), ne0);
        else return false;
    }
    return true;
}

static bool has_prefix(const std::string & s, const char * p) { return s.rfind(p, 0) == 0; }
static bool has_suffix(const std::string & s, const char * p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

// The global blocks' q/k projections reordered into rotate_half channel order:
// within every 64-wide head block dst[d] = src[2d] for d < 32 and
// dst[d] = src[2(d-32)+1] for d >= 32. Applies to the first `channels` output
// channels: rows of a weight ([in, out]) or entries of a bias / norm.
static void permute_pairs(std::vector<float> & v, int64_t ne0, int64_t channels) {
    const std::vector<float> src(v);
    auto perm = [](int64_t d) {
        const int64_t b = d % kHeadDim;
        return (d / kHeadDim) * kHeadDim + (b < kHalf ? 2 * b : 2 * (b - kHalf) + 1);
    };
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t p = perm(c);
        if (ne0 == kDim) std::copy(src.begin() + p * ne0, src.begin() + (p + 1) * ne0, v.begin() + c * ne0);
        else v[c] = src[p];
    }
}

// The same reorder on a quantized weight: quantization blocks never cross a
// row, so whole stored rows are moved verbatim and the bytes stay exact.
static void permute_rows_bytes(std::vector<char> & bytes, size_t row_bytes, int64_t channels) {
    const std::vector<char> src(bytes);
    auto perm = [](int64_t d) {
        const int64_t b = d % kHeadDim;
        return (d / kHeadDim) * kHeadDim + (b < kHalf ? 2 * b : 2 * (b - kHalf) + 1);
    };
    for (int64_t c = 0; c < channels; ++c) {
        const int64_t p = perm(c);
        std::copy(src.begin() + p * row_bytes, src.begin() + (p + 1) * row_bytes, bytes.begin() + c * row_bytes);
    }
}

} // namespace

// ---- model ---------------------------------------------------------------

struct model::impl {
    backend be;
    gguf_loader file;
    ggml_backend_buffer_t host_weights = nullptr; // GGUF bytes bound to a backend buffer
    ggml_backend_buffer_t weights = nullptr;     // weights on the backend (CPU: == host_weights)
    ggml_context * device_ctx = nullptr;
    ggml_context * derived_ctx = nullptr;       // load-time products, see graph_builder::find
    ggml_backend_buffer_t derived_buffer = nullptr;
    std::unordered_map<std::string, ggml_tensor *> derived;
    stream_state st;
    model_info info;
    model_options opt;
    std::vector<float> periods;                // encoder RoPE periods from the checkpoint
    std::string error;
    int count = 0;                             // Stream._count: committed frames
    std::vector<std::vector<float>> pending;  // Stream._pending: buffered prefix frames (CHW)
    ggml_gallocr_t galloc = nullptr;      // one compute buffer for every step shape, see allocator()
    // Persistent streaming-step graph (CUDA): built once per bucket extent and
    // reused across steps, so the backend's captured CUDA graphs replay. The
    // per-step variation lives in the contents of the state tensors (input,
    // RoPE tables, masks, set_rows indices), never in the graph itself.
    ggml_context * step_ctx = nullptr;
    ggml_cgraph * step_gf = nullptr;
    ggml_tensor * step_pose = nullptr, * step_depth = nullptr, * step_conf = nullptr;
    int64_t step_bucket = -1;
    bool step_valid = false;   // the allocator's current plan serves step_gf
    std::vector<uint16_t> mask_host, bank_host; // host staging for the masks
    uint16_t visible16 = 0, hidden16 = 0;

    int frame_count() const { return count + static_cast<int>(pending.size()); }
    bool ready() const { return count >= info.scale_frames; }
    bool fail(const std::string & what) {
        if (error.empty()) error = what;
        return false;
    }

    ggml_tensor * state_tensor(const char * name, ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
        auto * t = ggml_new_tensor_4d(st.ctx, type, n0, n1, n2, n3);
        if (t) ggml_set_name(t, name);
        return t;
    }

    bool set_bytes(ggml_tensor * t, const void * data, size_t bytes) {
        if (!t) return fail("stream state tensor is missing");
        ggml_backend_tensor_set(t, data, 0, bytes);
        return true;
    }
    bool set_floats(ggml_tensor * t, const std::vector<float> & v) {
        if (v.size() != static_cast<size_t>(ggml_nelements(t))) return fail("positional table size mismatch");
        return set_bytes(t, v.data(), v.size() * sizeof(float));
    }

    bool set_rope_tables(ggml_tensor * cos_p, ggml_tensor * sin_p,
                         const std::vector<float> & cos_t, const std::vector<float> & sin_t) {
        std::vector<float> cp, sp;
        pair_rope_tables(cos_t, sin_t, cp, sp);
        return set_floats(cos_p, cp) && set_floats(sin_p, sp);
    }

    bool upload_constants() {
        const float mean[3] = {0.485f, 0.456f, 0.406f}, stddev[3] = {0.229f, 0.224f, 0.225f}, one = 1.0f;
        if (!set_bytes(st.mean, mean, sizeof(mean)) || !set_bytes(st.std, stddev, sizeof(stddev)) ||
            !set_bytes(st.one, &one, sizeof(one))) return false;
        if (st.pool_mask) {
            // Every row starts hidden; the streaming steps widen the visible
            // prefix from the host (model::online).
            const size_t n = size_t(st.kv_total > st.max_frames ? st.kv_total : st.max_frames);
            std::vector<uint16_t> hidden(n, hidden16);
            if (!set_bytes(st.pool_mask, hidden.data(), st.kv_total * sizeof(uint16_t)) ||
                !set_bytes(st.bank_mask, hidden.data(), st.max_frames * sizeof(uint16_t))) return false;
        }
        std::vector<float> cos_t, sin_t;
        encoder_rope_tables(periods, st.pp_w, st.pp_h, cos_t, sin_t);
        if (!set_rope_tables(st.enc_cos, st.enc_sin, cos_t, sin_t)) return false;
        frame_rope_tables(st.pp_w, st.pp_h, cos_t, sin_t);
        if (!set_rope_tables(st.frame_cos, st.frame_sin, cos_t, sin_t)) return false;
        rope3d_tables(st.pp_w, st.pp_h, st.scale, 0, cos_t, sin_t);
        if (!set_rope_tables(st.prefix_cos, st.prefix_sin, cos_t, sin_t)) return false;
        for (int i = 0; i < 4; ++i) {
            dpt_pos_table(st.pp_w, st.pp_h, static_cast<int>(st.pos[i]->ne[2]), info.width, info.height, 0.1f, cos_t);
            if (!set_floats(st.pos[i], cos_t)) return false;
        }
        dpt_pos_table(st.width, st.height, static_cast<int>(st.pos_out->ne[2]), info.width, info.height, 0.1f, cos_t);
        if (!set_floats(st.pos_out, cos_t)) return false;
        return true;
    }

    // One gallocr for the prefix batch and the streaming step. The two shapes never
    // run at the same time, so the buffer only needs the larger of them: a gallocr
    // re-plans when the node count changes (ggml_dyn_tallocr_reset drops the chunk
    // maxima), i.e. it frees the smaller graph's buffer before the larger one is
    // allocated. One gallocr per shape would keep both buffers resident.
    ggml_gallocr_t allocator() {
        if (!galloc) galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be.get()));
        return galloc;
    }
};

model::model() : p_(std::make_unique<impl>()) {}
model::~model() { release(); }
model::model(model && o) noexcept = default;
model & model::operator=(model && o) noexcept = default;

bool model::load(const std::string & path, const std::string & backend_name, const model_options & options) {
    release();
    auto & I = *p_;
    if (!I.file.open(path)) { I.error = I.file.error(); return false; }
    if (!I.be.init(backend_name, options.threads, options.tf32_off)) { I.error = I.be.error(); return false; }
    auto & info = I.info;
    auto & st = I.st;
    auto & file = I.file;
    I.opt = options;

    // ---- metadata ----
    info.graph_version = file.str("lingbot-map2.graph_version", "missing");
    if (info.graph_version != kGraphVersion) return I.fail("GGUF graph contract is missing or incompatible: " + info.graph_version);
    info.weight_type = file.str("lingbot-map2.weight_type", "unknown");
    info.head_f16 = file.str("lingbot-map2.head_dtype", "f32") == "f16";
    info.spatial_rope = file.str("lingbot-map2.spatial_rope", "max");
    info.scale_frames = file.i32("lingbot-map2.scale_frames", 0);
    info.sliding_window = file.i32("lingbot-map2.sliding_window", 0);
    info.camera_iterations = file.i32("lingbot-map2.camera_iterations", 0);
    info.max_frames = file.i32("lingbot-map2.max_frames", 0);
    info.width = file.i32("lingbot-map2.width", 0);
    info.height = file.i32("lingbot-map2.height", 0);
    if (info.scale_frames < 1 || info.sliding_window < 0 || info.max_frames < info.scale_frames ||
        info.width % kPatch || info.height % kPatch) {
        return I.fail("unsupported checkpoint geometry in GGUF metadata");
    }
    if (info.camera_iterations != kCameraIters || info.spatial_rope != "max") {
        return I.fail("unsupported checkpoint configuration in GGUF metadata");
    }

    // ---- bind the GGUF bytes, read host-side products ----
    void * base = ggml_get_mem_buffer(file.context());
    const size_t bytes = ggml_get_mem_size(file.context());
    I.host_weights = ggml_backend_cpu_buffer_from_ptr(base, bytes);
    if (!I.host_weights) return I.fail("failed to bind GGUF weights to host memory");
    for (ggml_tensor * t = ggml_get_first_tensor(file.context()); t; t = ggml_get_next_tensor(file.context(), t)) {
        t->buffer = I.host_weights;
    }

    struct product { std::string name; ggml_type type; int64_t ne[4]; std::vector<char> bytes; };
    std::vector<product> products;
    auto add_bytes = [&](const std::string & name, ggml_type type, const int64_t * ne, std::vector<char> && bytes) {
        // A later rule for the same tensor supersedes the generic F32 copy.
        for (auto & p : products) {
            if (p.name == name) { p.type = type; std::copy(ne, ne + 4, p.ne); p.bytes = std::move(bytes); return; }
        }
        product p = {name, type, {ne[0], ne[1], ne[2], ne[3]}, std::move(bytes)};
        products.push_back(std::move(p));
    };
    // Product with the shape of its source tensor.
    auto add = [&](const std::string & name, ggml_type type, int64_t ne0, std::vector<float> && v) -> bool {
        const auto * src = file.require(name);
        if (!src) return I.fail("missing tensor " + name);
        std::vector<char> bytes;
        if (!pack_floats(type, v, ne0, bytes)) return I.fail("cannot store the derived weight " + name);
        const int64_t ne[4] = {src->ne[0], src->ne[1], src->ne[2], src->ne[3]};
        add_bytes(name, type, ne, std::move(bytes));
        return true;
    };
    auto source = [&](ggml_tensor * t, std::vector<float> & v) -> bool {
        if (host_floats(t, v)) return true;
        return I.fail("cannot read tensor " + std::string(ggml_get_name(t)) + " from the GGUF");
    };
    for (ggml_tensor * t = ggml_get_first_tensor(file.context()); t; t = ggml_get_next_tensor(file.context(), t)) {
        if (t->type == GGML_TYPE_I8) continue; // the loader's binary blob
        const std::string name = ggml_get_name(t);
        std::vector<float> v;
        // F32 copies of every non-GEMM weight (tokens, norms, biases, LayerScale,
        // conv kernels) and of every head weight: under autocast these enter
        // element-wise ops / norms / convs at parameter dtype (F32); only the
        // bf16 GEMMs consume bf16, and a GEMM weight is a 2-D [out, in] matrix
        // (gamma is 2-D as well, hence the explicit exclusion).
        const bool matrix = t->ne[2] == 1 && t->ne[3] == 1 && has_suffix(name, ".weight") &&
                            !has_suffix(name, ".gamma");
        const bool head = has_prefix(name, "camera_head.") || has_prefix(name, "depth_head.");
        // The DINO qkv bias is derived below together with its mask.
        const bool masked_bias = has_prefix(name, "aggregator.patch_embed.blocks.") && has_suffix(name, ".attn.qkv.bias");
        // A GGUF that declares its head dtype (convert_lingbot2.py --head-dtype
        // f16) keeps its 2-D head weights F16: the F32 copy would sit next to the
        // stored one on the device and the head GEMV would read twice the bytes.
        const bool f16_matrix = I.info.head_f16 && t->type == GGML_TYPE_F16 && matrix && head;
        if (t->type != GGML_TYPE_F32 && (!matrix || head) && !masked_bias && !f16_matrix) {
            if (!source(t, v) || !add(name, GGML_TYPE_F32, t->ne[0], std::move(v))) return false;
        }
        if (has_prefix(name, "aggregator.patch_embed.blocks.") && has_suffix(name, ".attn.qkv.bias")) {
            // LinearKMaskedBias
            std::vector<float> mask;
            if (!source(t, v) || !source(file.require(name + "_mask"), mask)) return false;
            for (size_t i = 0; i < v.size(); ++i) v[i] *= mask[i];
            if (!add(name, GGML_TYPE_F32, t->ne[0], std::move(v))) return false;
        }
        if (has_prefix(name, "aggregator.global_blocks.") &&
            (has_suffix(name, ".attn.qkv.weight") || has_suffix(name, ".attn.qkv.bias") ||
             has_suffix(name, ".attn.q_norm.weight") || has_suffix(name, ".attn.q_norm.bias") ||
             has_suffix(name, ".attn.k_norm.weight") || has_suffix(name, ".attn.k_norm.bias"))) {
            if (ggml_is_quantized(t->type)) {
                // Only the GEMM matrix is quantized (scripts/convert_lingbot2.py);
                // reorder its stored rows so no second rounding happens.
                if (!has_suffix(name, ".attn.qkv.weight")) return I.fail("quantized tensor must stay F32: " + name);
                const auto * begin = static_cast<const char *>(t->data);
                std::vector<char> bytes(begin, begin + ggml_nbytes(t));
                permute_rows_bytes(bytes, static_cast<size_t>(t->nb[1]), 2 * kDim);
                add_bytes(name, t->type, t->ne, std::move(bytes));
                continue;
            }
            if (!source(t, v)) return false;
            const bool qkv = has_suffix(name, ".attn.qkv.weight") || has_suffix(name, ".attn.qkv.bias");
            permute_pairs(v, t->ne[0], qkv ? 2 * kDim : kHeadDim);
            // The GEMM weight keeps the checkpoint storage; the bias and the
            // q/k norm parameters run outside autocast at F32.
            const ggml_type type = qkv && has_suffix(name, ".weight") ? (t->type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_BF16) : GGML_TYPE_F32;
            if (!add(name, type, t->ne[0], std::move(v))) return false;
        }
        if (name == "aggregator.patch_embed.rope_embed.periods") {
            if (!source(t, v)) return false;
            I.periods = v;
        }
        if (has_prefix(name, "depth_head.resize_layers.") && has_suffix(name, ".weight")) {
            // The 1x1-conv kernel of resize_shuffle: [cin, cout*k*k] with row
            // co*k*k + ry*k + rx (the sub-pixel offsets), built from the PyTorch
            // kernel [cin, cout, kh, kw] (= ggml [kw, kh, cout, cin]).
            const int64_t k = t->ne[0], cout = t->ne[2], cin = t->ne[3];
            if (t->ne[1] != k || cin * cout * k * k <= 0 || !source(t, v)) return I.fail("bad resize layer kernel " + name);
            std::vector<float> m(static_cast<size_t>(cin) * cout * k * k);
            for (int64_t ci = 0; ci < cin; ++ci)
                for (int64_t kh = 0; kh < k; ++kh)
                    for (int64_t kw = 0; kw < k; ++kw)
                        for (int64_t co = 0; co < cout; ++co) {
                            m[static_cast<size_t>(ci) + static_cast<size_t>(cin) * (co * k * k + kh * k + kw)] =
                                v[static_cast<size_t>(kw) + static_cast<size_t>(k) * (kh + k * (co + cout * ci))];
                        }
            std::vector<char> bytes;
            const int64_t ne[4] = {cin, cout * k * k, 1, 1};
            if (!pack_floats(GGML_TYPE_F32, m, cin, bytes)) return I.fail("cannot store the derived weight " + name);
            add_bytes(name + ".shuffle", GGML_TYPE_F32, ne, std::move(bytes));
        }
    }
    if (I.periods.size() != 16) return I.fail("encoder RoPE periods missing from GGUF");

    // ---- upload weights ----
    ggml_context * const weights_ctx = file.context();
    if (backend_name == "cpu") {
        I.weights = I.host_weights;
        I.host_weights = nullptr;
    } else {
        size_t n_tensors = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(weights_ctx); t; t = ggml_get_next_tensor(weights_ctx, t)) {
            if (t->type != GGML_TYPE_I8) ++n_tensors;
        }
        ggml_init_params dp = {ggml_tensor_overhead() * (n_tensors + 8), nullptr, true};
        I.device_ctx = ggml_init(dp);
        if (!I.device_ctx) return I.fail("failed to create device weight context");
        for (ggml_tensor * s = ggml_get_first_tensor(weights_ctx); s; s = ggml_get_next_tensor(weights_ctx, s)) {
            if (s->type == GGML_TYPE_I8) continue;
            auto * d = ggml_dup_tensor(I.device_ctx, s);
            ggml_set_name(d, ggml_get_name(s));
        }
        I.weights = ggml_backend_alloc_ctx_tensors(I.device_ctx, I.be.get());
        if (!I.weights) return I.fail("failed to allocate device weight tensors");
        for (ggml_tensor * s = ggml_get_first_tensor(weights_ctx); s; s = ggml_get_next_tensor(weights_ctx, s)) {
            if (s->type == GGML_TYPE_I8) continue;
            auto * d = ggml_get_tensor(I.device_ctx, ggml_get_name(s));
            ggml_backend_tensor_set(d, s->data, 0, ggml_nbytes(s));
            s->buffer = d->buffer;
            s->data = d->data;
            for (int k = 0; k < GGML_MAX_DIMS; ++k) s->nb[k] = d->nb[k];
        }
        ggml_backend_synchronize(I.be.get());
    }

    // ---- derived tensors ----
    ggml_init_params xp = {ggml_tensor_overhead() * (products.size() + 8), nullptr, true};
    I.derived_ctx = ggml_init(xp);
    if (!I.derived_ctx) return I.fail("failed to create derived weight context");
    std::vector<ggml_tensor *> derived_tensors;
    for (const auto & p : products) {
        auto * d = ggml_new_tensor(I.derived_ctx, p.type, 4, p.ne);
        ggml_set_name(d, p.name.c_str());
        derived_tensors.push_back(d);
    }
    I.derived_buffer = ggml_backend_alloc_ctx_tensors(I.derived_ctx, I.be.get());
    if (!I.derived_buffer) return I.fail("failed to allocate derived weight tensors");
    for (size_t i = 0; i < products.size(); ++i) {
        auto * d = derived_tensors[i];
        // The derived buffer lives on the compute device; the product is packed
        // on the host (pack_floats / verbatim quantized rows), then uploaded.
        if (ggml_nbytes(d) != products[i].bytes.size()) return I.fail("derived weight size mismatch: " + products[i].name);
        ggml_backend_tensor_set(d, products[i].bytes.data(), 0, ggml_nbytes(d));
        I.derived.emplace(products[i].name, d);
    }

    // ---- stream state ----
    const int P = (info.width / kPatch) * (info.height / kPatch);
    st.width = info.width; st.height = info.height;
    st.pp_w = info.width / kPatch; st.pp_h = info.height / kPatch; st.patches = P;
    st.scale = info.scale_frames; st.window = info.sliding_window; st.max_frames = info.max_frames;
    st.pages = st.scale + st.window; // a streaming frame reuses the page of the frame that leaves the window
    st.kv_total = static_cast<int64_t>(st.pages) * P + static_cast<int64_t>(st.max_frames) * kSpecial;
    st.special_at = static_cast<int64_t>(st.scale) * P; // the prefix batch wrote pages 0..scale-1
    const int T = kSpecial + P;
    const ggml_type kv = kv_type(options.kv);
    // Vulkan accumulates GEMMs in F16 unless asked otherwise (CUDA and CPU do it in F32);
    // its flash-attention needs bf16 K/V, see pool_type.
    const char * reg_name = "";
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(I.be.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        reg_name = reg ? ggml_backend_reg_name(reg) : "";
        st.f32_acc = !strcmp(reg_name, "Vulkan");
    }
    st.f16_pool = !strcmp(reg_name, "CUDA") || !strcmp(reg_name, "CPU");
    st.cuda_graphs = !strcmp(reg_name, "CUDA");
    const ggml_type pool = pool_type(kv, st.f16_pool);
    const int banks = kCameraIters * kCameraDepth;
    const size_t ctx_size = ggml_tensor_overhead() * (64 + kLayers * 2 + banks * 2 + 7);
    ggml_init_params sp = {ctx_size, nullptr, true};
    st.ctx = ggml_init(sp);
    if (!st.ctx) return I.fail("failed to create stream state context");
    st.input = I.state_tensor("input", GGML_TYPE_F32, st.width, st.height, 3, st.scale);
    st.mean = I.state_tensor("mean", GGML_TYPE_F32, 3, 1, 1, 1);
    st.std = I.state_tensor("std", GGML_TYPE_F32, 3, 1, 1, 1);
    st.one = I.state_tensor("one", GGML_TYPE_F32, 1, 1, 1, 1);
    st.enc_cos = I.state_tensor("enc_cos", GGML_TYPE_F32, kHeadDim, P, 1, 1);
    st.enc_sin = I.state_tensor("enc_sin", GGML_TYPE_F32, kHeadDim, P, 1, 1);
    st.frame_cos = I.state_tensor("frame_cos", GGML_TYPE_F32, kHeadDim, T, 1, 1);
    st.frame_sin = I.state_tensor("frame_sin", GGML_TYPE_F32, kHeadDim, T, 1, 1);
    st.prefix_cos = I.state_tensor("prefix_cos", GGML_TYPE_F32, kHeadDim, static_cast<int64_t>(T) * st.scale, 1, 1);
    st.prefix_sin = I.state_tensor("prefix_sin", GGML_TYPE_F32, kHeadDim, static_cast<int64_t>(T) * st.scale, 1, 1);
    st.rope_cos = I.state_tensor("rope_cos", GGML_TYPE_F32, kHeadDim, T, 1, 1);
    st.rope_sin = I.state_tensor("rope_sin", GGML_TYPE_F32, kHeadDim, T, 1, 1);
    const int dpt_channels[4] = {256, 512, 1024, 1024};
    for (int i = 0; i < 4; ++i) {
        st.pos[i] = I.state_tensor(("dpt_pos" + std::to_string(i)).c_str(), GGML_TYPE_F32, st.pp_w, st.pp_h, dpt_channels[i], 1);
    }
    st.pos_out = I.state_tensor("dpt_pos_out", GGML_TYPE_F32, st.width, st.height, 128, 1);
    if (st.cuda_graphs) {
        // Step-invariance state: fixed addresses, per-step contents (online).
        st.pool_mask = I.state_tensor("pool_mask", GGML_TYPE_F16, st.kv_total, 1, 1, 1);
        st.bank_mask = I.state_tensor("bank_mask", GGML_TYPE_F16, st.max_frames, 1, 1, 1);
        st.idx_page = I.state_tensor("idx_page", GGML_TYPE_I32, st.patches, 1, 1, 1);
        st.idx_special = I.state_tensor("idx_special", GGML_TYPE_I32, kSpecial, 1, 1, 1);
        st.idx_bank = I.state_tensor("idx_bank", GGML_TYPE_I32, 1, 1, 1, 1);
        st.idx_shift_src = I.state_tensor("idx_shift_src", GGML_TYPE_I32, st.shift_rows(), kHeads * kLayers, 1, 1);
        st.idx_shift_dst = I.state_tensor("idx_shift_dst", GGML_TYPE_I32, st.shift_rows(), kHeads * kLayers, 1, 1);
        I.hidden16 = ggml_fp32_to_fp16(-INFINITY);
        I.visible16 = 0;
    }
    st.pool_k = I.state_tensor("pool_k", pool, kHeadDim, st.kv_total, kHeads * kLayers, 1);
    st.pool_v = I.state_tensor("pool_v", pool, kHeadDim, st.kv_total, kHeads * kLayers, 1);
    st.bank_k.resize(banks);
    st.bank_v.resize(banks);
    for (int i = 0; i < banks; ++i) {
        st.bank_k[i] = I.state_tensor("bank_k", GGML_TYPE_F32, 2 * kHeadDim, st.max_frames, kHeads, 1);
        st.bank_v[i] = I.state_tensor("bank_v", GGML_TYPE_F32, 2 * kHeadDim, st.max_frames, kHeads, 1);
    }
    st.buffer = ggml_backend_alloc_ctx_tensors(st.ctx, I.be.get());
    if (!st.buffer) return I.fail("failed to allocate stream state tensors");
    ggml_backend_buffer_clear(st.buffer, 0);
    if (!I.upload_constants()) return I.fail("failed to upload stream constants");
    return true;
}

void model::release() {
    if (!p_) return;
    auto & I = *p_;
    if (I.galloc) ggml_gallocr_free(I.galloc);
    I.galloc = nullptr;
    if (I.step_ctx) ggml_free(I.step_ctx); // owns the cached step graph
    I.step_ctx = nullptr;
    I.step_gf = nullptr;
    I.step_valid = false;
    if (I.st.buffer) ggml_backend_buffer_free(I.st.buffer);
    if (I.st.ctx) ggml_free(I.st.ctx);
    if (I.derived_buffer) ggml_backend_buffer_free(I.derived_buffer);
    if (I.derived_ctx) ggml_free(I.derived_ctx);
    if (I.weights) ggml_backend_buffer_free(I.weights);
    if (I.host_weights) ggml_backend_buffer_free(I.host_weights);
    if (I.device_ctx) ggml_free(I.device_ctx);
    I.st = {};
    I.derived.clear();
    I.weights = nullptr;
    I.host_weights = nullptr;
    I.device_ctx = nullptr;
    I.derived_ctx = nullptr;
    I.derived_buffer = nullptr;
    I.periods.clear();
    I.info = {};
    I.opt = {};
    I.count = 0;
    I.pending.clear();
    I.error.clear();
    I.be.release();
    I.file.close();
}

void model::reset() {
    if (!p_ || !p_->st.ctx) return;
    p_->count = 0;
    p_->pending.clear();
    p_->st.special_at = static_cast<int64_t>(p_->st.scale) * p_->st.patches;
    ggml_backend_buffer_clear(p_->st.buffer, 0);
    if (!p_->upload_constants()) p_->fail("failed to re-upload stream constants");
}

int model::frame_count() const { return p_ ? p_->frame_count() : 0; }
bool model::ready() const { return p_ && p_->ready(); }
const model_info & model::info() const { return p_->info; }
bool model::device_memory(size_t & used, size_t & total) const {
    if (!p_ || !p_->be.get()) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(p_->be.get());
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) return false;
    size_t free = 0;
    ggml_backend_synchronize(p_->be.get());
    ggml_backend_dev_memory(dev, &free, &total);
    used = total - free;
    return true;
}
const std::string & model::error() const { return p_->error; }

bool model::online(const float * frame_chw, bool persistent, std::vector<output> * outputs) {
    auto & I = *p_;
    if (!I.be.get() || !I.st.ctx) return I.fail("model is not loaded");
    if (!persistent && !I.ready()) return I.fail("the initialization prefix must be persistent");
    if (I.frame_count() >= I.info.max_frames) return I.fail("committed temporal capacity reached; start a new stream");
    if (!frame_chw) return I.fail("frame is null");
    if (outputs) outputs->clear();
    auto & st = I.st;
    const int W = st.width, H = st.height;
    const auto t_step = std::chrono::steady_clock::now();
    I.pending.emplace_back(frame_chw, frame_chw + static_cast<size_t>(W) * H * 3);
    if (!I.ready() && static_cast<int>(I.pending.size()) < st.scale) return true;
    const int N = static_cast<int>(I.pending.size());

    // [frames, 3, H, W] -> GGML [W, H, 3, N]
    std::vector<float> pixels(static_cast<size_t>(W) * H * 3 * N);
    for (int n = 0; n < N; ++n) {
        const float * f = I.pending[n].data();
        for (int c = 0; c < 3; ++c) for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            pixels[x + static_cast<size_t>(W) * (y + static_cast<size_t>(H) * (c + 3 * n))] = f[(c * H + y) * W + x];
        }
    }
    if (!I.set_bytes(st.input, pixels.data(), pixels.size() * sizeof(float))) return false;
    std::vector<float> cos_t, sin_t;
    st.shift = st.needs_shift(I.count);
    if (st.shift) st.special_at += st.patches; // the pool moves with this step, see graph_builder::shift_specials
    if (I.count != 0) {
        rope3d_tables(st.pp_w, st.pp_h, 1, I.count, cos_t, sin_t);
        if (!I.set_rope_tables(st.rope_cos, st.rope_sin, cos_t, sin_t)) return false;
        // PagedKVCache.begin() for the pending step: the keys of frames i < scale
        // or i >= max(scale, count + 1 - window) plus every special token, a
        // dense prefix of the pool. Until the ring is full, that prefix only
        // holds after the special tokens moved past the fresh page of the frame.
        st.visible = st.visible_rows(I.count);
        st.bucket = st.bucket_rows(st.visible);
    }
    if (st.cuda_graphs && I.count != 0) {
        // Per-step contents of the step-invariance state: the set_rows
        // destinations and the visibility masks. The tensors keep their
        // addresses, so a captured CUDA graph replays with new contents.
        const int64_t page = st.slot(I.count);
        std::vector<int32_t> idx(size_t(st.patches));
        for (int i = 0; i < st.patches; ++i) idx[i] = int32_t(page * st.patches + i);
        if (!I.set_bytes(st.idx_page, idx.data(), idx.size() * sizeof(int32_t))) return false;
        const int64_t base = st.special_at + int64_t(I.count) * kSpecial;
        int32_t special[kSpecial];
        for (int i = 0; i < kSpecial; ++i) special[i] = int32_t(base + i);
        if (!I.set_bytes(st.idx_special, special, sizeof(special))) return false;
        const int32_t brow = I.count;
        if (!I.set_bytes(st.idx_bank, &brow, sizeof(brow))) return false;
        // The special move: the live rows go one page down (st->special_at is
        // already the post-shift position), the padding rows copy in place.
        // Without a shift every row stays put - the ring is full and the
        // region no longer moves. The fused pool gathers every layer and head
        // at once: ids[r + hl*srows] is the row of slot (r, head*layer),
        // matching the get_rows/set_rows indexing (the (r, hl) dims pass
        // through, only the pool row comes from the ids).
        const int64_t live = st.shift ? int64_t(I.count) * kSpecial : 0;
        const int64_t srows = st.shift_rows();
        const int hl_total = kHeads * kLayers;
        std::vector<int32_t> sidx, didx;
        sidx.resize(size_t(srows * hl_total));
        didx.resize(size_t(srows * hl_total));
        for (int hl = 0; hl < hl_total; ++hl) {
            for (int64_t r = 0; r < srows; ++r) {
                const int32_t from = int32_t(r < live ? st.special_at - st.patches + r : st.special_at + r);
                sidx[size_t(r + hl * srows)] = from;
                didx[size_t(r + hl * srows)] = int32_t(st.special_at + r);
            }
        }
        if (!I.set_bytes(st.idx_shift_src, sidx.data(), sidx.size() * sizeof(int32_t)) ||
            !I.set_bytes(st.idx_shift_dst, didx.data(), didx.size() * sizeof(int32_t))) return false;
        // pool_mask: [0, visible) visible, [visible, bucket) hidden; the rows
        // past bucket stay hidden from the upload. bank_mask: the written
        // rows [0, count + N) are visible, the rest stays hidden.
        if (I.mask_host.size() < size_t(st.bucket)) I.mask_host.resize(size_t(st.bucket));
        std::fill(I.mask_host.begin(), I.mask_host.begin() + st.visible, I.visible16);
        std::fill(I.mask_host.begin() + st.visible, I.mask_host.begin() + st.bucket, I.hidden16);
        if (!I.set_bytes(st.pool_mask, I.mask_host.data(), size_t(st.bucket) * sizeof(uint16_t))) return false;
        const int written = I.count + N;
        if (I.bank_host.size() < size_t(written)) I.bank_host.resize(size_t(written));
        std::fill(I.bank_host.begin(), I.bank_host.begin() + written, I.visible16);
        if (!I.set_bytes(st.bank_mask, I.bank_host.data(), size_t(written) * sizeof(uint16_t))) return false;
    }

    // ---- build, allocate, compute ----
    // LINGBOT_PROFILE=1: per-step wall split (upload / graph build / allocation / enqueue / GPU wait / readback) on stderr.
    static const bool profile = std::getenv("LINGBOT_PROFILE") != nullptr;
    using clock = std::chrono::steady_clock;
    auto elapsed_ms = [](const clock::time_point & t) {
        return std::chrono::duration<double, std::milli>(clock::now() - t).count();
    };
    auto t_stage = t_step;
    double t_upload = 0, t_build = 0, t_compute = 0;
    if (profile) { ggml_backend_synchronize(I.be.get()); t_upload = elapsed_ms(t_stage); t_stage = clock::now(); }
    const size_t gctx_size = ggml_tensor_overhead() * 16384 + ggml_graph_overhead_custom(16384, false);
    // The streaming step graph is cached per bucket extent (CUDA): rebuilding
    // it would hand the backend new node addresses and force a re-capture of
    // its CUDA graphs. The prefix batch and the dump steps keep the throwaway
    // graph of the previous design and invalidate the cache: their shape
    // re-plans the allocator, so the cached graph's addresses go stale.
    const bool dump_now = !I.opt.dump_dir.empty() && I.opt.dump_at == I.count;
    const bool cacheable = st.cuda_graphs && I.count != 0 && !dump_now;
    const bool cached = cacheable && I.step_valid && I.step_gf && I.step_bucket == st.bucket;
    ggml_context * gctx = nullptr;   // owned here unless the step graph cached it
    ggml_cgraph * gf = nullptr;
    graph_builder b;
    ggml_tensor * outs[3] = {};
    if (cached) {
        gf = I.step_gf;
        outs[0] = I.step_pose; outs[1] = I.step_depth; outs[2] = I.step_conf;
    } else {
        ggml_init_params gp = {gctx_size, nullptr, true};
        gctx = ggml_init(gp);
        if (!gctx) return I.fail("failed to create graph context");
        gf = ggml_new_graph_custom(gctx, 16384, false);
        b.ctx = gctx; b.gf = gf; b.file = &I.file; b.derived = &I.derived; b.st = &st;
        b.count = I.count; b.frames = N; b.kv = kv_type(I.opt.kv);
        b.dump = dump_now;
        if (!b.build()) { I.error = b.error.empty() ? "failed to build graph" : b.error; ggml_free(gctx); return false; }
        if (const char * dg = getenv("LINGBOT_DUMP_GRAPH"); dg && dg[0]) {
            // one-shot step-graph dump for fusion analysis: op / shape / strides /
            // consumer count / src node indices per node (TSV, one line per node)
            std::unordered_map<const ggml_tensor *, int> node_idx;
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) node_idx[ggml_graph_node(gf, i)] = i;
            std::vector<int> uses(n_nodes, 0);
            for (int i = 0; i < n_nodes; ++i)
                for (int s = 0; s < GGML_MAX_SRC; ++s)
                    if (ggml_graph_node(gf, i)->src[s]) {
                        auto it = node_idx.find(ggml_graph_node(gf, i)->src[s]);
                        if (it != node_idx.end()) uses[it->second]++;
                    }
            if (FILE * f = fopen(dg, "w")) {
                for (int i = 0; i < n_nodes; ++i) {
                    const ggml_tensor * t = ggml_graph_node(gf, i);
                    const int out = (t->flags & GGML_TENSOR_FLAG_OUTPUT) ? 1 : 0;
                    fprintf(f, "%d\t%s\t%s\t%s\t%lld,%lld,%lld,%lld\t%zu,%zu,%zu,%zu\t%d\t%d",
                            i, ggml_op_name(t->op), t->name, ggml_type_name(t->type),
                            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                            t->nb[0], t->nb[1], t->nb[2], t->nb[3], uses[i] + out, out);
                    for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                        auto it = node_idx.find(t->src[s]);
                        fprintf(f, "\t%d:%s", it != node_idx.end() ? it->second : -1, t->src[s]->name);
                    }
                    fprintf(f, "\n");
                }
                fclose(f);
            }
        }
        outs[0] = b.pose_enc; outs[1] = b.depth; outs[2] = b.depth_conf;
        if (cacheable) {
            if (I.step_ctx) ggml_free(I.step_ctx);
            I.step_ctx = gctx; I.step_gf = gf; I.step_bucket = st.bucket;
            I.step_pose = outs[0]; I.step_depth = outs[1]; I.step_conf = outs[2];
            gctx = nullptr;  // ownership moved into the cache
        }
    }
    const double t_graph = profile ? elapsed_ms(t_stage) : 0.0;
    if (profile) t_stage = clock::now();
    // The cached graph allocates nothing new: ggml_gallocr_alloc_graph keeps
    // the plan (and with it every tensor address) while the node pointers and
    // sizes are unchanged, which is what lets the captured CUDA graphs replay.
    ggml_gallocr_t ga = I.allocator();
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
        if (gctx) ggml_free(gctx);
        return I.fail("failed to allocate compute graph");
    }
    if (profile) { t_build = elapsed_ms(t_stage); t_stage = clock::now(); }
    if (profile) { ggml_backend_synchronize(I.be.get()); t_stage = clock::now(); }
    const ggml_status status = ggml_backend_graph_compute(I.be.get(), gf);
    if (profile) { t_compute = elapsed_ms(t_stage); t_stage = clock::now(); }
    if (profile) { ggml_backend_synchronize(I.be.get()); }
    I.step_valid = cacheable;  // a prefix or dump step re-planned the allocator
    if (status == GGML_STATUS_SUCCESS) {
        // Read back before the graph context (and its tensors) goes away.
        const size_t px = static_cast<size_t>(W) * H;
        std::vector<float> pose(9 * N), depth(px * N), conf(px * N);
        ggml_backend_tensor_get(outs[0], pose.data(), 0, pose.size() * sizeof(float));
        ggml_backend_tensor_get(outs[1], depth.data(), 0, depth.size() * sizeof(float));
        ggml_backend_tensor_get(outs[2], conf.data(), 0, conf.size() * sizeof(float));
        if (b.dump) {
            for (const auto & c : b.captures) {
                std::vector<float> v(static_cast<size_t>(ggml_nelements(c.second)));
                ggml_backend_tensor_get(c.second, v.data(), 0, v.size() * sizeof(float));
                const std::string path = I.opt.dump_dir + "/" + c.first + "_" + std::to_string(I.count) + ".f32";
                std::ofstream f(path, std::ios::binary);
                f.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
                if (!f) { ggml_free(gctx); return I.fail("failed to write " + path); }
            }
            // The K/V pool of the first global layer (pool storage type) the
            // attention above read from; the fused pool keeps every layer,
            // the view cuts the first 16 head-slots.
            ggml_tensor * fused[2] = { st.pool_k, st.pool_v };
            for (int j = 0; j < 2; ++j) {
                ggml_tensor * layer0 = ggml_view_4d(st.ctx, fused[j], fused[j]->ne[0], fused[j]->ne[1], 16, 1,
                                                    fused[j]->nb[1], fused[j]->nb[2], fused[j]->nb[2] * 16, 0);
                std::vector<uint8_t> raw(ggml_nbytes(layer0));
                ggml_backend_tensor_get(layer0, raw.data(), 0, raw.size());
                const std::string path = I.opt.dump_dir + (j ? "/pool_v0_" : "/pool_k0_") + std::to_string(I.count) + ".raw";
                std::ofstream f(path, std::ios::binary);
                f.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
                if (!f) { ggml_free(gctx); return I.fail("failed to write " + path); }
            }
        }
        if (profile) {
            const double t_wait = elapsed_ms(t_stage);
            t_stage = clock::now();
            // Device memory after the step (whole device, so pools are read as deltas
            // between the frames=8 and the first frames=1 line).
            size_t dev_used = 0, dev_total = 0;
            device_memory(dev_used, dev_total);
            std::fprintf(stderr, "PROFILE frames=%d count=%d nodes=%d upload=%.1f graph=%.1f alloc=%.1f enqueue=%.1f wait=%.1f readback=%.1f ms dev=%.0fMB\n",
                         N, I.count, ggml_graph_n_nodes(gf), t_upload, t_graph, t_build, t_compute, t_wait, elapsed_ms(t_stage),
                         static_cast<double>(dev_used) / (1024.0 * 1024.0));
        }
        if (outputs) {
            outputs->resize(N);
            for (int n = 0; n < N; ++n) {
                output & o = (*outputs)[n];
                decode_frame(pose.data() + 9 * n, I.count + n, H, W, o);
                o.depth.assign(depth.begin() + n * static_cast<int64_t>(px), depth.begin() + (n + 1) * static_cast<int64_t>(px));
                o.depth_conf.assign(conf.begin() + n * static_cast<int64_t>(px), conf.begin() + (n + 1) * static_cast<int64_t>(px));
                if (!all_finite(o.pose_enc) || !all_finite(o.c2w) || !all_finite(o.intrinsics) ||
                    !all_finite(o.depth) || !all_finite(o.depth_conf)) {
                    ggml_free(gctx);
                    return I.fail("model produced non-finite predictions");
                }
            }
        }
    }
    st.shift = false;
    if (gctx) ggml_free(gctx);
    if (status != GGML_STATUS_SUCCESS) return I.fail("backend failed to compute the graph");

    // ---- commit ----
    // Transient steps leave the pool and banks as they are: the next step at
    // the same frame index rewrites the same page, special slots and bank rows.
    // The frame itself was predicted, so it never joins a later batch (the
    // Python Stream keeps nothing pending either).
    I.pending.clear();
    if (persistent) I.count += N;
    return true;
}

} // namespace lingbot
