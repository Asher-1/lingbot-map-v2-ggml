// Streaming CLI for the ggml LingBot-Map 2.0 engine.
//
//   lingbot-map2-cli MODEL.gguf IMAGE_FLOAT32.bin BACKEND H W OUT.bin FRAMES [stream-dir] [viz-dir]
//
// IMAGE_FLOAT32.bin holds FRAMES frames of [3, H, W] float32 RGB in [0, 1]
// (already cover-resized). Frames are pushed through model::online exactly
// like lingbot_map2.aggregator.stream.Stream; every decoded frame is written
// to stream-dir/frame_XXXX.bin (LBF3) with a "FRAME i/n" line on stdout, and
// the whole stream is written to OUT.bin (LBO1: pose_enc + depth) and
// OUT.bin.post (LBP2: c2w + intrinsics + depth_conf), the same containers as
// the v1 engine's CLI.
//
//   lingbot-map2-cli MODEL.gguf BACKEND --pipe
//
// Pipe mode for a Python driver (ggml_infer.py) that decides `persistent` per
// frame exactly like lingbot_map2 Stream.online. stdin, per frame: uint32 'LBIQ',
// uint32 persistent, 3*H*W float32 CHW in [0, 1]. stdout: one text line
// "READY w=.. h=.. scale=.. window=.. iters=.. max_frames=.. weight=.. ggml=..", then per frame uint32
// n_outputs and for every output uint32 frame, h, w followed by pose_enc[9],
// c2w[16], intrinsics[4], depth[h*w], depth_conf[h*w] float32. A request with
// magic 'LBRS' (no payload) resets the stream for a new sequence and answers
// n_outputs = 0. EOF on stdin ends the run; an online failure is reported on
// stderr with exit code 1.
#include "lingbot_map2.h"

#include <ggml.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <algorithm>

namespace {

template <typename T> void put(std::ofstream & f, const T & v) {
    f.write(reinterpret_cast<const char *>(&v), sizeof(T));
}
void put_floats(std::ofstream & f, const std::vector<float> & v) {
    f.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

constexpr uint32_t kPipeMagic = 0x4c424951; // 'LBIQ'
constexpr uint32_t kPipeReset = 0x4c425253; // 'LBRS'

int run_pipe(lingbot::model & model) {
    const lingbot::model_info & info = model.info();
    std::printf("READY w=%d h=%d scale=%d window=%d iters=%d max_frames=%d weight=%s ggml=%s\n", info.width, info.height,
               info.scale_frames, info.sliding_window, info.camera_iterations, info.max_frames, info.weight_type.c_str(),
               ggml_version());
    std::fflush(stdout);
    std::vector<float> frame(static_cast<size_t>(3) * info.width * info.height);
    int step = 0;
    for (;;) {
        uint32_t header[2];
        if (std::fread(header, sizeof(header), 1, stdin) != 1) break; // EOF: the driver closed the stream
        if (header[0] == kPipeReset) {
            model.reset();
            const uint32_t n = 0;
            if (std::fwrite(&n, sizeof(n), 1, stdout) != 1) return 2;
            std::fflush(stdout);
            step = 0;
            continue;
        }
        if (header[0] != kPipeMagic) { std::fprintf(stderr, "bad pipe request at step %d\n", step); return 2; }
        if (std::fread(frame.data(), sizeof(float), frame.size(), stdin) != frame.size()) {
            std::fprintf(stderr, "truncated frame at step %d\n", step);
            return 2;
        }
        std::vector<lingbot::output> outs;
        if (!model.online(frame.data(), header[1] != 0, &outs)) {
            std::fprintf(stderr, "online failed at step %d (frame %d): %s\n", step, model.frame_count(), model.error().c_str());
            return 1;
        }
        const uint32_t n = static_cast<uint32_t>(outs.size());
        if (std::fwrite(&n, sizeof(n), 1, stdout) != 1) return 2;
        for (const lingbot::output & o : outs) {
            const uint32_t head[3] = {static_cast<uint32_t>(o.frame), static_cast<uint32_t>(o.height), static_cast<uint32_t>(o.width)};
            auto floats = [&](const std::vector<float> & v) {
                return std::fwrite(v.data(), sizeof(float), v.size(), stdout) == v.size();
            };
            if (std::fwrite(head, sizeof(head), 1, stdout) != 1 || !floats(o.pose_enc) || !floats(o.c2w) ||
                !floats(o.intrinsics) || !floats(o.depth) || !floats(o.depth_conf)) return 2;
        }
        std::fflush(stdout);
        ++step;
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    lingbot::model_options options;
    int keyframe_interval = 1;
    int num_keyframes = -1; // >= 0: demo.py's exact_keyframe_ids policy
    int dump_at = -1;
    std::string dump_dir;
    bool pipe = false;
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
            else { std::fprintf(stderr, "invalid --kv-dtype '%s' (bf16|f16|f32)\n", v.c_str()); return 2; }
        }
        else if (a == "--keyframe-interval") keyframe_interval = std::atoi(next_value("--keyframe-interval"));
        else if (a == "--num-keyframes") num_keyframes = std::atoi(next_value("--num-keyframes"));
        else if (a == "--threads") options.threads = std::atoi(next_value("--threads"));
        else if (a == "--tf32") options.tf32_off = false;
        else if (a == "--dump-dir") dump_dir = next_value("--dump-dir");
        else if (a == "--dump-at") dump_at = std::atoi(next_value("--dump-at"));
        else if (a == "--pipe") pipe = true;
        else if (a.rfind("--", 0) == 0) { std::fprintf(stderr, "unknown flag: %s\n", a.c_str()); return 2; }
        else positional.push_back(argv[i]);
    }
    if (pipe) {
        if (positional.size() != 3) {
            std::fprintf(stderr, "usage: %s MODEL.gguf BACKEND --pipe [--kv-dtype ..] [--threads N] [--tf32]\n", argv[0]);
            return 2;
        }
        lingbot::model model;
        if (!model.load(positional[1], positional[2], options)) {
            std::fprintf(stderr, "load failed: %s\n", model.error().c_str());
            return 1;
        }
        return run_pipe(model);
    }
    if (positional.size() < 8) {
        std::fprintf(stderr,
            "usage: %s MODEL.gguf IMAGE_FLOAT32.bin BACKEND H W OUT.bin FRAMES [stream-dir] [viz-dir]\n"
            "       %s MODEL.gguf BACKEND --pipe   (frame-by-frame stdin/stdout, see ggml_infer.py)\n"
            "options:\n"
            "  --kv-dtype bf16|f16|f32     paged K/V pool storage (default bf16, the Python engine's dtype)\n"
            "  --keyframe-interval N       commit only every N-th streaming frame (transient steps in between)\n"
            "  --num-keyframes K           commit exactly K frames, demo.py's default exact_keyframe_ids policy\n"
            "                              (exclusive with --keyframe-interval)\n"
            "  --threads N / --tf32       CPU threads / allow cuBLAS TF32 for the F32 heads\n"
            "  --dump-dir DIR --dump-at N  write selected F32 intermediates of stream frame N\n",
            argv[0], argv[0]);
        return 2;
    }
    argv = positional.data();
    argc = static_cast<int>(positional.size());
    const std::string backend = argv[3];
    const int h = std::atoi(argv[4]);
    const int w = std::atoi(argv[5]);
    const int requested_frames = std::atoi(argv[7]);
    const char * stream_dir = argc > 8 && argv[8][0] ? argv[8] : nullptr;
    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
        options.dump_dir = dump_dir;
        options.dump_at = dump_at < 0 ? 0 : dump_at;
    }
    if (stream_dir) std::filesystem::create_directories(stream_dir);

    std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
    if (!in) { std::fprintf(stderr, "cannot open input: %s\n", argv[2]); return 2; }
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0);
    if (bytes % sizeof(float) != 0) { std::fprintf(stderr, "input is not float32\n"); return 2; }
    std::vector<float> image(bytes / sizeof(float));
    in.read(reinterpret_cast<char *>(image.data()), static_cast<std::streamsize>(bytes));
    const size_t frame_values = static_cast<size_t>(3) * h * w;
    if (frame_values == 0 || image.size() % frame_values != 0) {
        std::fprintf(stderr, "input size does not match [F,3,%d,%d]\n", h, w);
        return 2;
    }
    const int frames = requested_frames > 0 ? requested_frames : static_cast<int>(image.size() / frame_values);
    if (frames <= 0 || image.size() != frame_values * static_cast<size_t>(frames)) {
        std::fprintf(stderr, "input contains %zu values, expected exactly %d frame(s)\n", image.size(), frames);
        return 2;
    }

    lingbot::model model;
    if (!model.load(argv[1], backend, options)) {
        std::fprintf(stderr, "load failed: %s\n", model.error().c_str());
        return 1;
    }
    const lingbot::model_info & info = model.info();
    if (info.width != w || info.height != h) {
        std::fprintf(stderr, "checkpoint geometry is %dx%d, input is %dx%d\n", info.width, info.height, w, h);
        return 2;
    }

    std::vector<float> all_pose, all_depth, all_conf, all_c2w, all_intr;
    int decoded = 0;
    // The prefix is always persistent. Afterwards --keyframe-interval N commits
    // every N-th frame (Python uniform_keyframe_ids); --num-keyframes K commits
    // exactly K frames, the default policy of demo.py (exact_keyframe_ids): every
    // frame while FRAMES <= K, otherwise the prefix plus K - prefix uniformly
    // spaced frames through the last one. Without either flag every frame commits.
    std::vector<char> committed(static_cast<size_t>(frames), 1);
    if (num_keyframes >= 0) {
        if (keyframe_interval > 1) {
            std::fprintf(stderr, "cannot set both --keyframe-interval and --num-keyframes\n");
            return 2;
        }
        if (num_keyframes < info.scale_frames) {
            std::fprintf(stderr, "--num-keyframes must be at least the %d-frame prefix\n", info.scale_frames);
            return 2;
        }
        const int scale = info.scale_frames, remaining = num_keyframes - scale;
        if (frames > num_keyframes) {
            std::fill(committed.begin() + scale, committed.end(), 0);
            if (remaining == 1) committed.back() = 1;
            else if (remaining > 1) {
                const int span = frames - 1 - scale, denom = remaining - 1;
                for (int i = 0; i < remaining; ++i) committed[scale + (2 * i * span + denom) / (2 * denom)] = 1;
            }
        }
    } else if (keyframe_interval > 1) {
        for (int f = info.scale_frames; f < frames; ++f) committed[f] = (f - info.scale_frames) % keyframe_interval == 0;
    }
    for (int f = 0; f < frames; ++f) {
        const bool persistent = committed[f] != 0;
        std::vector<lingbot::output> outs;
        if (!model.online(image.data() + static_cast<size_t>(f) * frame_values, persistent, &outs)) {
            std::fprintf(stderr, "online failed at frame %d: %s\n", f, model.error().c_str());
            return 1;
        }
        for (const lingbot::output & o : outs) {
            all_pose.insert(all_pose.end(), o.pose_enc.begin(), o.pose_enc.end());
            all_depth.insert(all_depth.end(), o.depth.begin(), o.depth.end());
            all_conf.insert(all_conf.end(), o.depth_conf.begin(), o.depth_conf.end());
            all_c2w.insert(all_c2w.end(), o.c2w.begin(), o.c2w.end());
            all_intr.insert(all_intr.end(), o.intrinsics.begin(), o.intrinsics.end());
            if (stream_dir) {
                // Arrival order: a transient frame shares the committed index
                // with the keyframe that follows it (Stream.frame_indices).
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/frame_%04d.bin", stream_dir, decoded);
                std::ofstream file(path, std::ios::binary);
                if (!file) { std::fprintf(stderr, "cannot open stream frame: %s\n", path); return 2; }
                put(file, UINT32_C(0x4c424633)); // LBF3
                put(file, static_cast<uint32_t>(decoded));
                put(file, static_cast<uint32_t>(o.height));
                put(file, static_cast<uint32_t>(o.width));
                put_floats(file, o.pose_enc);
                put_floats(file, o.depth);
                put_floats(file, o.depth_conf);
                put_floats(file, o.c2w);
                put_floats(file, o.intrinsics);
            }
            std::printf("FRAME %d/%d\n", ++decoded, frames);
            std::fflush(stdout);
        }
    }

    std::printf("RESULT backend=%s frames=%d image=%dx%d depth_mean=%.8g pose_values=%zu\n",
                backend.c_str(), frames, h, w, all_depth.empty() ? 0.0 : all_depth[0], all_pose.size());

    std::ofstream dump(argv[6], std::ios::binary);
    if (!dump) { std::fprintf(stderr, "cannot open output: %s\n", argv[6]); return 2; }
    put(dump, UINT32_C(0x4c424f31)); // LBO1
    put(dump, static_cast<uint32_t>(all_pose.size()));
    put(dump, static_cast<uint32_t>(all_depth.size()));
    put_floats(dump, all_pose);
    put_floats(dump, all_depth);

    std::ofstream post(std::string(argv[6]) + ".post", std::ios::binary);
    if (!post) { std::fprintf(stderr, "cannot open postprocess output: %s.post\n", argv[6]); return 2; }
    put(post, UINT32_C(0x4c425032)); // LBP2: C2W, intrinsics, depth confidence
    put(post, static_cast<uint32_t>(all_c2w.size()));
    put(post, static_cast<uint32_t>(all_intr.size()));
    put(post, static_cast<uint32_t>(all_conf.size()));
    put_floats(post, all_c2w);
    put_floats(post, all_intr);
    put_floats(post, all_conf);
    return 0;
}
