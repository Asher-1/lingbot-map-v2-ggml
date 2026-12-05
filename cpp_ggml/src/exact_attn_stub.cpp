// Non-CUDA builds: no exact attention kernel, the backend passes through.
#include "exact_attn.h"

ggml_backend_t lingbot_exact_attn_wrap(ggml_backend_t backend) { return backend; }

bool lingbot_exact_attn_wants(const ggml_tensor *) { return false; }

bool lingbot_exact_attn_active() { return false; }
