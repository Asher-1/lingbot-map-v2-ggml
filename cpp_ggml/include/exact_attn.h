#pragma once

#include <ggml-backend.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact flash attention for the CUDA backend: the ggml-cuda MMA kernel
// accumulates P*V in F16, which shrinks every layer's output by ~1-2% over
// long K/V and drifts the pose over 96 frames. The wrapper computes the
// nodes named "exact_attn*" (GGML_OP_FLASH_ATTN_EXT, head_dim 64, F16 K/V,
// no mask) with an F32-accumulating tensor-core kernel on a private stream,
// ordered against the ggml stream with events; every other node is forwarded
// to the wrapped backend unchanged. Falls back to ggml for unsupported shapes.
// The wrapper takes ownership of `inner`; free the returned backend only.
ggml_backend_t lingbot_exact_attn_wrap(ggml_backend_t cuda_backend);

// True if the tensor can run on the exact kernel (shape and dtype checks).
bool lingbot_exact_attn_wants(const struct ggml_tensor * node);

// True when the exact kernel is in use on the current backend: the graph
// builder then hands it the bf16 query directly (skipping the F32 cast).
bool lingbot_exact_attn_active();

#ifdef __cplusplus
}
#endif
