#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lingbot {

// Metadata mirrored from the checkpoint config (lingbot-map2.* GGUF keys).
struct model_info {
    int scale_frames = 0;      // prefix frames processed in one batch (count == 0)
    int sliding_window = 0;    // chronological ring frames kept per layer
    int camera_iterations = 0; // CameraHead refinement iterations
    int max_frames = 0;        // committed temporal capacity of one stream
    int width = 0;             // input geometry the checkpoint was trained for
    int height = 0;
    std::string spatial_rope;  // "max": normalized patch centres for the 3D RoPE
    std::string weight_type;   // bf16 | f16 | f32 | q8_0 | q6_k | q4_k (see scripts/convert_lingbot2.py)
    bool head_f16 = false;     // true: the 2-D head weights are stored F16 and consumed as stored
    std::string graph_version;
};

// One decoded frame, mirroring demo.run_online_inference's pred_dict entries.
struct output {
    int frame = 0; // stream frame index this prediction belongs to
    int height = 0;
    int width = 0;
    std::vector<float> pose_enc;   // 9: last CameraHead iteration, activated (fov relu)
    std::vector<float> depth;      // H*W row-major, exp activation
    std::vector<float> depth_conf; // H*W row-major, 1 + exp activation
    std::vector<float> c2w;        // 16, row-major 4x4 camera-to-world
    std::vector<float> intrinsics; // fx, fy, cx, cy
};

// Storage type of the paged patch/special KV pool (PagedKVCache.dtype, bf16
// in the Python engine). The query is cast to the same type before attention.
enum class kv_dtype { bf16, f16, f32 };

struct model_options {
    kv_dtype kv = kv_dtype::bf16;
    int threads = 4;       // CPU backend threads
    bool tf32_off = true;  // keep cuBLAS F32 GEMMs at full F32 (heads are TF32-sensitive)
    // Diagnostics (no effect on values): dump selected F32 intermediates of one
    // streaming step into dump_dir/<name>_<count>.f32 when dump_at == count.
    std::string dump_dir;
    int dump_at = -1;
};

// LingBot-Map 2.0 online streaming model in pure ggml. One model owns one
// stream (see lingbot_map2.aggregator.stream.Stream): frames arriving before
// scale_frames are buffered and processed as one persistent prefix batch,
// afterwards one frame per step. Only persistent arrivals advance the clock.
class model {
public:
    model();
    ~model();
    model(model &&) noexcept;
    model & operator=(model &&) noexcept;
    model(const model &) = delete;
    model & operator=(const model &) = delete;

    bool load(const std::string & gguf_path, const std::string & backend_name,
              const model_options & options = {});

    // Push one RGB frame (CHW float32 in [0, 1], already resized to width x height
    // with the engine's cover_resize). `outputs` holds one entry per decoded
    // frame (scale_frames for the prefix step, one afterwards) and stays empty
    // while the frame was only buffered. Returns false with error() set.
    bool online(const float * frame_chw, bool persistent, std::vector<output> * outputs);

    void reset(); // drop the prefix, KV pool and camera banks; start a new stream
    int frame_count() const; // committed + pending frames
    bool ready() const;      // prefix processed
    const model_info & info() const;
    // Device memory of the loaded backend (total - free in `used`); false when
    // no GPU model is loaded (the CPU backend reports host memory).
    bool device_memory(size_t & used, size_t & total) const;
    const std::string & error() const;
    void release();

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace lingbot
