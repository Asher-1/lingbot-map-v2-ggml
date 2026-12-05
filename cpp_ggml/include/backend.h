#pragma once

#include <string>

#include <ggml-backend.h>

namespace lingbot {

// One compute backend for weights, constants and KV storage. Everything
// lives on this single backend, so graphs never cross a device boundary.
class backend {
public:
    // name: "cpu", "CUDA0", "Vulkan0", ... tf32_off: keep cuBLAS F32 GEMMs at
    // full F32 precision (the F32 camera/DPT heads are TF32-sensitive).
    bool init(const std::string & name, int threads, bool tf32_off);
    void release();
    ggml_backend_t get() const { return backend_; }
    const std::string & error() const { return error_; }

private:
    ggml_backend_t backend_ = nullptr;
    std::string error_;
};

} // namespace lingbot
