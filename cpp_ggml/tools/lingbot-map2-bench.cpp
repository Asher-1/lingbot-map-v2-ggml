// Streaming throughput benchmark for the ggml LingBot-Map 2.0 engine.
//
//   lingbot-map2-bench MODEL.gguf BACKEND H W FRAMES [IMAGE_FLOAT32.bin] [--kv-dype T] [--keyframe-interval N] [--threads N]
//
// Mirrors the Python protocol in scripts/benchmark_pytorch.py so the two
// engines are compared on the same contract: a warm-up stream, then one
// measured stream over FRAMES frames (scale_frames prefix + streaming), with
// the Uniform320 keyframe policy (every ceil(N/320)-th streaming frame
// commits, the prefix always does). Frames are a fixed mid-grey pattern unless
// a pack_images.py blob is given. One RESULT line in key=value form.
#include "lingbot_map2.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct sample { double prefix_ms, prefix_batch_ms, prefix_per_frame_ms, stream_median_ms, stream_p90_ms, stream_max_ms, stream_mean_ms; };

double ms_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

sample run_stream(lingbot::model & model, const std::vector<float> & image, int frames, int interval, int h, int w) {
    const size_t frame_values = static_cast<size_t>(3) * h * w;
    const int scale = model.info().scale_frames;
    model.reset();
    std::vector<lingbot::output> outs;
    std::vector<double> stream;
    stream.reserve(frames);
    double prefix_total = 0.0, prefix_batch = 0.0;
    for (int f = 0; f < frames; ++f) {
        const bool persistent = f < scale || (f - scale) % interval == 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!model.online(image.data() + static_cast<size_t>(f) * frame_values, persistent, &outs)) {
            std::fprintf(stderr, "online failed at frame %d: %s\n", f, model.error().c_str());
            std::exit(1);
        }
        const double ms = ms_since(t0);
        if (f < scale) {
            prefix_total += ms;
            if (outs.size() == static_cast<size_t>(scale)) prefix_batch = ms;
        } else {
            stream.push_back(ms);
        }
    }
    std::sort(stream.begin(), stream.end());
    sample s{};
    s.prefix_ms = prefix_total;
    s.prefix_batch_ms = prefix_batch;
    s.prefix_per_frame_ms = prefix_batch > 0 ? prefix_batch / scale : 0.0;
    s.stream_median_ms = stream[stream.size() / 2];
    s.stream_p90_ms = stream[std::min(stream.size() - 1, stream.size() * 9 / 10)];
    s.stream_max_ms = stream.back();
    double sum = 0.0;
    for (double v : stream) sum += v;
    s.stream_mean_ms = sum / stream.size();
    return s;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s MODEL.gguf BACKEND H W FRAMES [IMAGE_FLOAT32.bin] [--kv-dtype T] [--keyframe-interval N] [--threads N] [--tf32]\n", argv[0]);
        return 2;
    }
    lingbot::model_options options;
    int interval = 0;
    std::vector<char *> positional{argv[0]};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_value = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--kv-dtype") {
            const std::string v = next_value("--kv-dtype");
            if (v == "bf16") options.kv = lingbot::kv_dtype::bf16;
            else if (v == "f16") options.kv = lingbot::kv_dtype::f16;
            else if (v == "f32") options.kv = lingbot::kv_dtype::f32;
            else { std::fprintf(stderr, "invalid --kv-dtype '%s'\n", v.c_str()); return 2; }
        }
        else if (a == "--keyframe-interval") interval = std::atoi(next_value("--keyframe-interval"));
        else if (a == "--threads") options.threads = std::atoi(next_value("--threads"));
        else if (a == "--tf32") options.tf32_off = false;
        else if (a.rfind("--", 0) == 0) { std::fprintf(stderr, "unknown flag: %s\n", a.c_str()); return 2; }
        else positional.push_back(argv[i]);
    }
    if (positional.size() < 6) { std::fprintf(stderr, "too few positional arguments\n"); return 2; }
    const std::string backend = positional[2];
    const int h = std::atoi(positional[3]);
    const int w = std::atoi(positional[4]);
    const int frames = std::atoi(positional[5]);
    const char * blob = positional.size() > 6 && positional[6][0] ? positional[6] : nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    lingbot::model model;
    if (!model.load(positional[1], backend, options)) {
        std::fprintf(stderr, "load failed: %s\n", model.error().c_str());
        return 1;
    }
    const double load_ms = ms_since(t0);
    const lingbot::model_info & info = model.info();
    if (info.width != w || info.height != h) {
        std::fprintf(stderr, "checkpoint geometry is %dx%d, input is %dx%d\n", info.width, info.height, w, h);
        return 2;
    }
    if (interval <= 0) interval = (frames + 319) / 320; // Uniform320, the Python CLI default
    if (frames <= info.scale_frames) { std::fprintf(stderr, "FRAMES must exceed the %d-frame prefix\n", info.scale_frames); return 2; }

    const size_t frame_values = static_cast<size_t>(3) * h * w;
    std::vector<float> image(static_cast<size_t>(frames) * frame_values, 0.5f);
    if (blob) {
        std::ifstream in(blob, std::ios::binary | std::ios::ate);
        if (!in) { std::fprintf(stderr, "cannot open input: %s\n", blob); return 2; }
        const size_t bytes = static_cast<size_t>(in.tellg());
        in.seekg(0);
        if (bytes % sizeof(float) != 0 || bytes / sizeof(float) < image.size()) {
            std::fprintf(stderr, "input holds %zu values, need %zu ([F,3,%d,%d], F >= %d)\n", bytes / sizeof(float), image.size(), h, w, frames);
            return 2;
        }
        in.read(reinterpret_cast<char *>(image.data()), static_cast<std::streamsize>(image.size() * sizeof(float)));
    }

    size_t used_after_load = 0, total = 0, used_peak = 0;
    const bool has_memory = model.device_memory(used_after_load, total);

    run_stream(model, image, frames, interval, h, w); // warm-up: gallocr pools, CUDA kernels
    const sample s = run_stream(model, image, frames, interval, h, w);
    if (model.device_memory(used_peak, total)) used_peak = std::max(used_peak, used_after_load);

    const size_t model_bytes = std::filesystem::file_size(positional[1]);
    std::printf("RESULT engine=ggml backend=%s weights=%s kv=%s frames=%d stream_frames=%d image=%dx%d "
                "model_mb=%.1f load_ms=%.1f prefix_ms=%.1f prefix_batch_ms=%.1f prefix_per_frame_ms=%.3f "
                "stream_median_ms=%.3f stream_p90_ms=%.3f stream_max_ms=%.3f stream_mean_ms=%.3f stream_fps=%.2f "
                "device_used_after_load_mb=%.0f device_used_peak_mb=%.0f device_total_mb=%.0f\n",
                backend.c_str(), info.weight_type.c_str(),
                options.kv == lingbot::kv_dtype::bf16 ? "bf16" : options.kv == lingbot::kv_dtype::f16 ? "f16" : "f32",
                frames, frames - info.scale_frames, w, h,
                model_bytes / 1048576.0, load_ms, s.prefix_ms, s.prefix_batch_ms, s.prefix_per_frame_ms,
                s.stream_median_ms, s.stream_p90_ms, s.stream_max_ms, s.stream_mean_ms, 1000.0 / s.stream_median_ms,
                has_memory ? used_after_load / 1048576.0 : 0.0, has_memory ? used_peak / 1048576.0 : 0.0, has_memory ? total / 1048576.0 : 0.0);
    return 0;
}
