#include "backend.h"
#include "exact_attn.h"

#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <cstdlib>

namespace lingbot {

bool backend::init(const std::string & name, int threads, bool tf32_off) {
    release();
    // cuBLAS reads NVIDIA_TF32_OVERRIDE once, so it has to be in the
    // environment before the first CUDA handle is created. ggml sets
    // CUBLAS_TF32_TENSOR_OP_MATH unconditionally; this override is the
    // documented way back to F32 without patching ggml.
    if (tf32_off) {
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
    } else {
        unsetenv("NVIDIA_TF32_OVERRIDE");
    }
    ggml_backend_load_all();
    if (name == "cpu") {
        backend_ = ggml_backend_cpu_init();
        if (backend_) ggml_backend_cpu_set_n_threads(backend_, threads);
    } else {
        backend_ = ggml_backend_init_by_name(name.c_str(), nullptr);
        // The CUDA backend is wrapped: ggml runs every node except the marked
        // attention nodes, which get an F32-accumulating kernel.
        if (backend_) backend_ = lingbot_exact_attn_wrap(backend_);
    }
    if (!backend_) {
        error_ = "requested ggml backend is unavailable: " + name;
        return false;
    }
    return true;
}

void backend::release() {
    if (backend_) ggml_backend_free(backend_);
    backend_ = nullptr;
    error_.clear();
}

} // namespace lingbot
