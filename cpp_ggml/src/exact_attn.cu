// Exact flash attention for the global blocks of the streaming step.
//
// ggml-cuda's MMA flash-attention kernel accumulates P*V in an F16
// accumulator. Over 36k keys every layer's attention output shrinks by about
// 1-2% on average, 24 layers compound that into a visible pose drift. This
// kernel runs the same attention with F32 accumulators for both Q*K^T and P*V
// and an F32 online softmax, so the result matches the PyTorch reference
// (SDPA in autocast: F16/BF16 inputs, F32 accumulation) within F16 rounding.
//
// Tile: 128 queries x 64 keys, 8 warps of 16 queries, mma.m16n8k16.
// Split-K over the K/V axis (up to 16 chunks of >= 4096 keys) keeps the GPU
// busy when the query count is small (581 tokens per streaming frame).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "exact_attn.h"

namespace {

// Ampere instructions (mma.m16n8k16, cp.async). A build that also targets an
// older architecture gets empty placeholders for the two kernels: the host code
// of run() needs their symbols whatever the target, and wrap() declines on a
// device below compute capability 8.0, where the ggml flash-attention kernel is
// used.

#ifndef LB_THREADS
#define LB_THREADS 256
#endif
constexpr int kThreads = LB_THREADS;
constexpr int kWarps = kThreads / 32;
constexpr int kQ = kWarps * 16;   // queries per block
constexpr int kKeys = 64;         // keys per tile
constexpr int kStride = 72;       // shared row stride in halfs (bank-conflict free)
constexpr int kChunk = 4096;      // keys per split, at least
constexpr int kMaxSplit = 16;
// The Q tile is staged in shared memory only until it sits in registers; the
// same space then holds the double-buffered K/V tiles plus the per-tile
// additive mask row (two kKeys-half buffers).
constexpr int kSmemKV = (kQ > 4 * kKeys ? kQ : 4 * kKeys) * kStride; // halfs
constexpr int kSmem = (kSmemKV + 2 * kKeys) * int(sizeof(__half));
constexpr float kLog2e = 1.4426950408889634f;

struct attn_args {
    const void * q;              // F32 or BF16 queries (q_bf16 selects)
    const __half * k;
    const __half * v;
    const __half * mask;         // F16 additive broadcast row [kv], null when none
    float * out;
    float * part;   // [splits][H][Tq][64] unnormalized partial sums
    float * pm;     // [splits][H][Tq] running max, exp2 domain
    float * pl;     // [splits][H][Tq] running softmax sum
    int64_t q_nb1, q_nb2, kv_nb1, kv_nb2;   // strides in elements
    int64_t kv;
    int Tq, H, chunk, splits;
    bool q_bf16;
    float scale;
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t *>(&h);
}

// 2^x with the single-instruction MUFU.EX2 (about 2 ulp in F32): far below the
// F16 rounding of P, and it keeps the softmax from flooding the FP32 pipe (the
// library exp2f costs more than ten instructions per call). The ftz form is one
// instruction; without it ptxas adds a denormal fix-up (3 instructions) per call.
// Weights below 2^-126 are zero for every purpose here and the masked -1e30
// maps to exactly 0.
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(void * dst, const void * src, int bytes) {
    const uint32_t d = smem_u32(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_f32(float * d, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Four 8x8 tiles in A-fragment order: rows 0-7/cols 0-7, rows 8-15/cols 0-7,
// rows 0-7/cols 8-15, rows 8-15/cols 8-15 of a 16x16 block.
__device__ __forceinline__ void ldmatrix_x4(uint32_t * r, const __half * base) {
    const uint32_t a = smem_u32(base);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// B fragment of a 16(keys) x 8(dims) V tile stored key-major.
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t * r, const __half * base) {
    const uint32_t a = smem_u32(base);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__global__ void __launch_bounds__(kThreads) exact_attn_kernel(const attn_args p) {
    extern __shared__ __align__(16) __half smem[];
    __half * sQ = smem;
    __half * sK = smem;
    __half * sV = sK + 2 * kKeys * kStride;
    __half * sM = smem + kSmemKV; // per-buffer mask row of kKeys halfs

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int h = blockIdx.z;
    const int q0 = blockIdx.x * kQ;
    const int Tq = min(kQ, p.Tq - q0);
    const int64_t k0 = int64_t(blockIdx.y) * p.chunk;
    const int64_t k1 = k0 + p.chunk < p.kv ? k0 + p.chunk : p.kv;
    // A split holds p.chunk keys, at most kChunk (4096) unless the pool exceeds
    // 64M rows, so the key count is safe in int.
    const int nkeys = int(k1 - k0);
    const int nfull = nkeys / kKeys;                 // complete tiles
    const int ntiles = nfull + (nkeys % kKeys != 0); // plus the masked tail
    // ldmatrix.x4 rows/cols for a 16x16 tile: lanes 0-15 pick the rows, lanes
    // 16-31 the second column half.
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int lcol = (lane >> 4) << 3;

    // Q tile: F32 -> F16 in shared memory (zero for the queries past Tq). A
    // bf16 query widens exactly, so its F16 rounding is the one the F32 path
    // would produce after the cache cast.
    for (int idx = tid; idx < kQ * 64; idx += kThreads) {
        const int r = idx >> 6;
        const int d = idx & 63;
        float val = 0.0f;
        if (r < Tq) {
            if (p.q_bf16) {
                val = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(p.q)[int64_t(q0 + r) * p.q_nb1 + int64_t(h) * p.q_nb2 + d]);
            } else {
                val = reinterpret_cast<const float *>(p.q)[int64_t(q0 + r) * p.q_nb1 + int64_t(h) * p.q_nb2 + d];
            }
        }
        sQ[r * kStride + d] = __float2half_rn(val);
    }
    __syncthreads();

    auto issue = [&](int tile, int buf) {
        const int64_t key0 = k0 + int64_t(tile) * kKeys;
        const __half * kb = p.k + (key0 * p.kv_nb1 + int64_t(h) * p.kv_nb2);
        const __half * vb = p.v + (key0 * p.kv_nb1 + int64_t(h) * p.kv_nb2);
        __half * sk = sK + buf * kKeys * kStride;
        __half * sv = sV + buf * kKeys * kStride;
        for (int idx = tid; idx < kKeys * 8; idx += kThreads) {
            const int r = idx >> 3;
            const int c = idx & 7;
            // Rows past the end of the split are zero-filled (nothing is read).
            const int bytes = key0 + r < k1 ? 16 : 0;
            cp_async_16(sk + r * kStride + c * 8, kb + r * p.kv_nb1 + c * 8, bytes);
            cp_async_16(sv + r * kStride + c * 8, vb + r * p.kv_nb1 + c * 8, bytes);
        }
        if (p.mask) {
            // One additive value per key (the broadcast row of the [kv, 1] mask);
            // chunks past the split end zero-fill, keys past k1 are handled by
            // the tail-mask logic below.
            __half * sm = sM + buf * kKeys;
            const __half * mb = p.mask + key0;
            for (int idx = tid; idx < kKeys / 8; idx += kThreads) {
                int bytes = int(k1 - key0 - idx * 8);
                bytes = bytes < 0 ? 0 : (bytes > 16 ? 16 : bytes);
                cp_async_16(sm + idx * 8, mb + idx * 8, bytes);
            }
        }
    };

    // Q fragments stay in registers for the whole kernel.
    uint32_t qa[4][4];
    for (int ks = 0; ks < 4; ++ks) {
        ldmatrix_x4(qa[ks], sQ + (warp * 16 + lrow) * kStride + ks * 16 + lcol);
    }
    __syncthreads();   // sQ now becomes the K/V staging area

    issue(0, 0);
    cp_commit();
    issue(1, 1);
    cp_commit();

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float o[8][4] = {};
    const float sl = p.scale * kLog2e;

    // One key tile. The complete tiles run without any bounds check; the
    // masked variant is instantiated for the tail tile only.
    auto process = [&](auto masked, int t) {
        cp_wait<1>();
        __syncthreads();
        const int buf = t & 1;
        const __half * sk = sK + buf * kKeys * kStride;
        const __half * sv = sV + buf * kKeys * kStride;

        // The tile runs as two 32-key halves. The P*V product of a half is
        // issued right before the Q*K^T product of the next one: both are
        // asynchronous, so the tensor pipe keeps working while the warp runs
        // the scalar softmax in between (every warp is in the same phase, so
        // nothing else would fill these gaps). The S and P registers of a
        // half are dead once P*V is issued and are reused by the next half.

        // S = Q K^T for the keys [keys, keys + 32): K fragments as two 16x16
        // tiles along the keys.
        auto scores = [&](float (*s)[4], int keys) {
            // The registers still hold the probabilities of the previous half.
            for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) s[j][k] = 0.0f;
            for (int ks = 0; ks < 4; ++ks) {
                for (int jp = 0; jp < 2; ++jp) {
                    uint32_t kb[4];
                    ldmatrix_x4(kb, sk + (keys + jp * 16 + lrow) * kStride + ks * 16 + lcol);
                    mma_f32(s[2 * jp], qa[ks], kb[0], kb[2]);
                    mma_f32(s[2 * jp + 1], qa[ks], kb[1], kb[3]);
                }
            }
        };

        // Scale, tail mask, online softmax of the half; P as A fragments (F16,
        // exactly like the reference GEMM inputs).
        auto softmax = [&](float (*s)[4], uint32_t (*pa)[4], int keys) {
            // Row max (lanes with the same g share a row)
            float tm0 = -1e30f, tm1 = -1e30f;
            for (int j = 0; j < 4; ++j) {
                float v0 = s[j][0] * sl, v1 = s[j][1] * sl, v2 = s[j][2] * sl, v3 = s[j][3] * sl;
                if (p.mask) {
                    // The additive mask joins the scaled score in the natural
                    // domain; everything here lives in the exp2 domain. Rows
                    // g and g + 8 share the key column, hence one value pair.
                    const __half * mk = sM + (t & 1) * kKeys + keys;
                    const float ma = __half2float(mk[j * 8 + 2 * tig]) * kLog2e;
                    const float mb = __half2float(mk[j * 8 + 2 * tig + 1]) * kLog2e;
                    v0 += ma; v1 += mb; v2 += ma; v3 += mb;
                }
                if constexpr (decltype(masked)::value) {
                    // Rows past the end of the split are zero-filled: the mask is
                    // what keeps them out of the softmax.
                    const int rel = nkeys - (t * kKeys + keys + j * 8 + 2 * tig);
                    if (rel <= 0) { v0 = -1e30f; v1 = -1e30f; v2 = -1e30f; v3 = -1e30f; }
                    else if (rel == 1) { v1 = -1e30f; v3 = -1e30f; }
                }
                s[j][0] = v0; s[j][1] = v1; s[j][2] = v2; s[j][3] = v3;
                tm0 = fmaxf(tm0, fmaxf(v0, v1));
                tm1 = fmaxf(tm1, fmaxf(v2, v3));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));
            const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
            const float c0 = exp2_fast(m0 - mn0), c1 = exp2_fast(m1 - mn1);
            m0 = mn0;
            m1 = mn1;

            // P = exp(S - m), row sums, running-max rescale of O
            float ps0 = 0.0f, ps1 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                s[j][0] = exp2_fast(s[j][0] - m0);
                s[j][1] = exp2_fast(s[j][1] - m0);
                s[j][2] = exp2_fast(s[j][2] - m1);
                s[j][3] = exp2_fast(s[j][3] - m1);
                ps0 += s[j][0] + s[j][1];
                ps1 += s[j][2] + s[j][3];
            }
            // Row sums live on the four lanes that share a row.
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * c0 + ps0;
            l1 = l1 * c1 + ps1;
            for (int j = 0; j < 8; ++j) {
                o[j][0] *= c0;
                o[j][1] *= c0;
                o[j][2] *= c1;
                o[j][3] *= c1;
            }
            for (int jp = 0; jp < 2; ++jp) {
                pa[jp][0] = pack_f16x2(s[2 * jp][0], s[2 * jp][1]);
                pa[jp][1] = pack_f16x2(s[2 * jp][2], s[2 * jp][3]);
                pa[jp][2] = pack_f16x2(s[2 * jp + 1][0], s[2 * jp + 1][1]);
                pa[jp][3] = pack_f16x2(s[2 * jp + 1][2], s[2 * jp + 1][3]);
            }
        };

        // O += P V for the keys [keys, keys + 32)
        auto accumulate = [&](const uint32_t (*pa)[4], int keys) {
            for (int ks = 0; ks < 2; ++ks) {
                for (int j = 0; j < 8; ++j) {
                    uint32_t vb[2];
                    ldmatrix_x2_trans(vb, sv + (keys + ks * 16 + lrow) * kStride + j * 8);
                    mma_f32(o[j], pa[ks], vb[0], vb[1]);
                }
            }
        };

        float s[4][4];
        uint32_t pa[2][4];
        scores(s, 0);
        softmax(s, pa, 0);
        accumulate(pa, 0);
        scores(s, kKeys / 2);
        softmax(s, pa, kKeys / 2);
        accumulate(pa, kKeys / 2);

        __syncthreads();
        if (t + 2 < ntiles) issue(t + 2, buf);
        cp_commit();
    };

    for (int t = 0; t < nfull; ++t) process(std::false_type{}, t);
    if (nfull < ntiles) process(std::true_type{}, nfull);

    const int tq0 = q0 + warp * 16 + g;
    const int tq1 = tq0 + 8;
    const int64_t hrow = int64_t(h) * p.Tq;
    if (p.splits == 1) {
        const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
        if (tq0 < p.Tq) {
            float2 * d = reinterpret_cast<float2 *>(p.out + (int64_t(h) + p.H * int64_t(tq0)) * 64);
            for (int j = 0; j < 8; ++j) d[j * 4 + tig] = make_float2(o[j][0] * inv0, o[j][1] * inv0);
        }
        if (tq1 < p.Tq) {
            float2 * d = reinterpret_cast<float2 *>(p.out + (int64_t(h) + p.H * int64_t(tq1)) * 64);
            for (int j = 0; j < 8; ++j) d[j * 4 + tig] = make_float2(o[j][2] * inv1, o[j][3] * inv1);
        }
    } else {
        const int64_t row = int64_t(blockIdx.y) * p.H * p.Tq + hrow;
        if (tq0 < p.Tq) {
            float2 * d = reinterpret_cast<float2 *>(p.part + (row + tq0) * 64);
            for (int j = 0; j < 8; ++j) d[j * 4 + tig] = make_float2(o[j][0], o[j][1]);
            p.pm[row + tq0] = m0;
            p.pl[row + tq0] = l0;
        }
        if (tq1 < p.Tq) {
            float2 * d = reinterpret_cast<float2 *>(p.part + (row + tq1) * 64);
            for (int j = 0; j < 8; ++j) d[j * 4 + tig] = make_float2(o[j][2], o[j][3]);
            p.pm[row + tq1] = m1;
            p.pl[row + tq1] = l1;
        }
    }
}

// out = sum_s exp2(m_s - M) part_s / sum_s exp2(m_s - M) l_s
__global__ void exact_attn_combine_kernel(const attn_args p) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t rows = int64_t(p.H) * p.Tq;
    if (idx >= rows * 64) return;
    const int d = int(idx & 63);
    const int64_t row = idx >> 6;
    const int t = int(row % p.Tq);
    const int h = int(row / p.Tq);
    float m = -1e30f;
    for (int s = 0; s < p.splits; ++s) m = fmaxf(m, p.pm[s * rows + row]);
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < p.splits; ++s) {
        const int64_t r = s * rows + row;
        const float w = exp2f(p.pm[r] - m);
        l += w * p.pl[r];
        acc += w * p.part[r * 64 + d];
    }
    // ggml flash-attention output is [head_dim, heads, T, B]
    p.out[(int64_t(h) + p.H * t) * 64 + d] = acc / l;
}
#else
__global__ void exact_attn_kernel(const attn_args) {}
__global__ void exact_attn_combine_kernel(const attn_args) {}
#endif // __CUDA_ARCH__ >= 800


#define CUDA_OK(call)                                                                     \
    do {                                                                                    \
        const cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "exact_attn: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

struct exact_ctx {
    ggml_backend_t inner = nullptr;
    cudaStream_t stream = nullptr;
    ggml_backend_event_t ev_in = nullptr;
    ggml_backend_event_t ev_out = nullptr;
    void * work = nullptr;
    size_t work_bytes = 0;
    int device = 0;
};

bool wants(const ggml_tensor * node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT) return false;
    if (strncmp(node->name, "exact_attn", 10) != 0) return false;
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    if (!q || !k || !v) return false;
    // src[3] may carry the additive F16 mask as one broadcast row ([kv, 1],
    // the shape the CUDA ggml kernels broadcast too); sinks and kv_rows
    // (src[4+]) stay unsupported.
    const ggml_tensor * mask = node->src[3];
    for (int i = 4; i < GGML_MAX_SRC; ++i) if (node->src[i]) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] ||
                 mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
                 mask->nb[0] != sizeof(__half))) return false;
    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_BF16) || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (q->ne[0] != 64 || k->ne[0] != 64 || v->ne[0] != 64) return false;
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) return false;
    if (q->ne[1] < 1 || k->ne[1] < 1 || v->ne[1] != k->ne[1] || k->ne[2] != q->ne[2] || v->ne[2] != q->ne[2]) return false;
    if (k->nb[0] != sizeof(__half) || v->nb[0] != sizeof(__half)) return false;
    if (q->nb[0] != size_t(q->type == GGML_TYPE_BF16 ? 2 : 4)) return false;
    // Every K/V row is fetched with 16-byte copies.
    if (k->nb[1] % 16 || v->nb[1] % 16 || k->nb[2] % 16 || v->nb[2] % 16) return false;
    return ggml_get_op_params_f32(node, 1) == 0.0f && ggml_get_op_params_f32(node, 2) == 0.0f; // no ALiBi, no logit softcap
}

#if !defined(__CUDA_ARCH__)
bool run(exact_ctx * c, ggml_tensor * node) {
    attn_args p{};
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * mask = node->src[3];
    p.q = q->data;
    p.k = reinterpret_cast<const __half *>(k->data);
    p.v = reinterpret_cast<const __half *>(v->data);
    p.mask = mask ? reinterpret_cast<const __half *>(mask->data) : nullptr;
    p.out = reinterpret_cast<float *>(node->data);
    p.q_bf16 = q->type == GGML_TYPE_BF16;
    p.q_nb1 = int64_t(q->nb[1] / (p.q_bf16 ? 2 : 4));
    p.q_nb2 = int64_t(q->nb[2] / (p.q_bf16 ? 2 : 4));
    p.kv_nb1 = int64_t(k->nb[1] / sizeof(__half));
    p.kv_nb2 = int64_t(k->nb[2] / sizeof(__half));
    p.kv = k->ne[1];
    p.Tq = int(q->ne[1]);
    p.H = int(q->ne[2]);
    p.scale = ggml_get_op_params_f32(node, 0);

    const int splits = std::clamp(int((p.kv + kChunk - 1) / kChunk), 1, kMaxSplit);
    p.splits = splits;
    p.chunk = int((p.kv + splits - 1) / splits);
    const size_t rows = size_t(p.H) * p.Tq;
    if (splits > 1) {
        const size_t bytes = (splits * rows * 64 + 2 * splits * rows) * sizeof(float);
        if (bytes > c->work_bytes) {
            CUDA_OK(cudaFree(c->work));
            CUDA_OK(cudaMalloc(&c->work, bytes));
            c->work_bytes = bytes;
        }
        p.part = reinterpret_cast<float *>(c->work);
        p.pm = p.part + splits * rows * 64;
        p.pl = p.pm + splits * rows;
    }

    static bool attr_set = false;
    if (!attr_set) {
        CUDA_OK(cudaFuncSetAttribute(exact_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        attr_set = true;
    }

    // The ggml stream produces the inputs and consumes the output: order the
    // private stream with events, no host synchronization.
    c->inner->iface.event_record(c->inner, c->ev_in);
    CUDA_OK(cudaStreamWaitEvent(c->stream, reinterpret_cast<cudaEvent_t>(c->ev_in->context), 0));
    exact_attn_kernel<<<dim3((p.Tq + kQ - 1) / kQ, splits, p.H), kThreads, kSmem, c->stream>>>(p);
    if (splits > 1) {
        const int64_t n = int64_t(rows) * 64;
        exact_attn_combine_kernel<<<dim3(int((n + 255) / 256)), 256, 0, c->stream>>>(p);
    }
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaEventRecord(reinterpret_cast<cudaEvent_t>(c->ev_out->context), c->stream));
    c->inner->iface.event_wait(c->inner, c->ev_out);
    return true;
}
#endif // !__CUDA_ARCH__


exact_ctx * ctx_of(ggml_backend_t b) { return static_cast<exact_ctx *>(b->context); }
bool run(exact_ctx * c, ggml_tensor * node); // host code only, see above

static void free_(ggml_backend_t b);
static bool is_wrapper(ggml_backend_t b) { return b && b->context && b->iface.free == free_; }

#define FWD0(ret, name)                                                                  \
    static ret name(ggml_backend_t b) { return ctx_of(b)->inner->iface.name(ctx_of(b)->inner); }
#define FWD_EVENT(name)                                                                  \
    static void name(ggml_backend_t b, ggml_backend_event_t e) {                       \
        ctx_of(b)->inner->iface.name(ctx_of(b)->inner, e);                              \
    }

FWD0(const char *, get_name)

static void free_(ggml_backend_t b) {
    exact_ctx * c = ctx_of(b);
    cudaStreamSynchronize(c->stream);
    cudaStreamDestroy(c->stream);
    ggml_backend_event_t events[2] = { c->ev_in, c->ev_out };
    for (ggml_backend_event_t e : events) {
        if (e) ggml_backend_event_free(e);
    }
    if (c->work) cudaFree(c->work);
    c->inner->iface.free(c->inner);
    delete c;
    delete b;
}

FWD_EVENT(event_record)
FWD_EVENT(event_wait)

static void synchronize_(ggml_backend_t b) {
    exact_ctx * c = ctx_of(b);
    cudaStreamSynchronize(c->stream);
    c->inner->iface.synchronize(c->inner);
}

static enum ggml_status graph_compute_(ggml_backend_t b, ggml_cgraph * g) {
    exact_ctx * c = ctx_of(b);
    cudaSetDevice(c->device);
    int i = 0;
    while (i < g->n_nodes) {
        int j = i;
        while (j < g->n_nodes && !wants(g->nodes[j])) ++j;
        if (j > i) {
            // Node range [i, j) of the graph, as ggml_graph_view does (it is not exported).
            struct ggml_cgraph seg = {};
            seg.n_nodes = j - i;
            seg.nodes = g->nodes + i;
            seg.use_counts = g->use_counts;
            seg.visited_hash_set = g->visited_hash_set;
            seg.order = g->order;
            const enum ggml_status st = c->inner->iface.graph_compute(c->inner, &seg);
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        if (j >= g->n_nodes) break;
        // A node named for the exact kernel must run on it: the ggml kernel
        // would accumulate P*V in F16 and drift the pose unnoticed.
        if (!wants(g->nodes[j])) return GGML_STATUS_FAILED;
        if (!run(c, g->nodes[j])) return GGML_STATUS_FAILED;
        i = j + 1;
    }
    return GGML_STATUS_SUCCESS;
}

static void set_tensor_async_(ggml_backend_t b, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ctx_of(b)->inner->iface.set_tensor_async(ctx_of(b)->inner, tensor, data, offset, size);
}
static void get_tensor_async_(ggml_backend_t b, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ctx_of(b)->inner->iface.get_tensor_async(ctx_of(b)->inner, tensor, data, offset, size);
}
static void set_tensor_2d_async_(ggml_backend_t b, ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ctx_of(b)->inner->iface.set_tensor_2d_async(ctx_of(b)->inner, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}
static void get_tensor_2d_async_(ggml_backend_t b, const ggml_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ctx_of(b)->inner->iface.get_tensor_2d_async(ctx_of(b)->inner, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}
static bool cpy_tensor_async_(ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * s, ggml_tensor * d) {
    // Either side may be this wrapper: the CUDA implementation reads the
    // backend context, so hand it the wrapped backends.
    const ggml_backend_t is = is_wrapper(src) ? ctx_of(src)->inner : src;
    const ggml_backend_t id = is_wrapper(dst) ? ctx_of(dst)->inner : dst;
    return id->iface.cpy_tensor_async(is, id, s, d);
}

} // namespace

bool lingbot_exact_attn_wants(const ggml_tensor * node) { return wants(node); }

// Set once the wrapper took over a CUDA backend (LINGBOT_EXACT_ATTN=0 or a
// non-CUDA backend leaves it false).
static bool g_active = false;

bool lingbot_exact_attn_active() { return g_active; }

ggml_backend_t lingbot_exact_attn_wrap(ggml_backend_t inner) {
    // LINGBOT_EXACT_ATTN=0 keeps the ggml flash-attention kernel (A/B switch).
    static const bool disabled = std::getenv("LINGBOT_EXACT_ATTN") && std::strcmp(std::getenv("LINGBOT_EXACT_ATTN"), "0") == 0;
    if (disabled) return inner;
    // The CUDA backend is identified through its registry: its own
    // ggml_backend_is_cuda lives in the dynamically loaded backend library.
    ggml_backend_reg_t reg = inner ? ggml_backend_dev_backend_reg(ggml_backend_get_device(inner)) : nullptr;
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") != 0) return inner;
    if (!inner->iface.event_record || !inner->iface.event_wait) return inner;
    exact_ctx * c = new exact_ctx();
    c->inner = inner;
    cudaGetDevice(&c->device);
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c->device) != cudaSuccess || major < 8) {
        std::fprintf(stderr, "exact_attn: needs compute capability 8.0, this device has %d.x: ggml attention is used\n", major);
        delete c;
        return inner;
    }
    if (cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "exact_attn: cannot create a CUDA stream (%s), ggml attention is used\n", cudaGetErrorString(cudaGetLastError()));
        delete c;
        return inner;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(inner);
    c->ev_in = ggml_backend_event_new(dev);
    c->ev_out = ggml_backend_event_new(dev);
    if (!c->ev_in || !c->ev_out) {
        std::fprintf(stderr, "exact_attn: cannot create CUDA events, ggml attention is used\n");
        if (c->ev_in) ggml_backend_event_free(c->ev_in);
        if (c->ev_out) ggml_backend_event_free(c->ev_out);
        cudaStreamDestroy(c->stream);
        delete c;
        return inner;
    }
    ggml_backend_t b = new ggml_backend();
    b->guid = inner->guid; // points at the CUDA backend's static GUID
    b->device = inner->device;
    b->context = c;
    b->iface = inner->iface;
    b->iface.get_name = get_name;
    b->iface.free = free_;
    b->iface.set_tensor_async = set_tensor_async_;
    b->iface.get_tensor_async = get_tensor_async_;
    b->iface.set_tensor_2d_async = set_tensor_2d_async_;
    b->iface.get_tensor_2d_async = get_tensor_2d_async_;
    b->iface.cpy_tensor_async = cpy_tensor_async_;
    b->iface.synchronize = synchronize_;
    b->iface.graph_plan_create = nullptr;
    b->iface.graph_plan_free = nullptr;
    b->iface.graph_plan_update = nullptr;
    b->iface.graph_plan_compute = nullptr;
    b->iface.graph_compute = graph_compute_;
    b->iface.event_record = event_record;
    b->iface.event_wait = event_wait;
    b->iface.graph_optimize = nullptr;
    g_active = true;
    return b;
}
