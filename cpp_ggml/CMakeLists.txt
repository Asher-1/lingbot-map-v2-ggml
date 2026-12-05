cmake_minimum_required(VERSION 3.21)
project(lingbot_map2_ggml LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LINGBOT_GGML_CUDA "Enable the ggml CUDA backend" OFF)
option(LINGBOT_GGML_VULKAN "Enable the ggml Vulkan backend" OFF)
set(LINGBOT_GGML_CUDA_ARCHITECTURES "" CACHE STRING "CUDA architectures passed to ggml (empty keeps ggml default)")
option(LINGBOT_GGML_CUDA_FORCE_CUBLAS "Use cuBLAS f32 accumulation for quantized CUDA weights instead of MMQ" ON)
option(LINGBOT_GGML_CUDA_GRAPHS "Capture and replay the streaming step as CUDA graphs (engine is step-invariant)" ON)

if(LINGBOT_GGML_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(LINGBOT_GGML_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "${LINGBOT_GGML_CUDA_ARCHITECTURES}" CACHE STRING "" FORCE)
    endif()
    if(LINGBOT_GGML_CUDA_FORCE_CUBLAS)
        set(GGML_CUDA_FORCE_CUBLAS ON CACHE BOOL "" FORCE)
    endif()
    if(LINGBOT_GGML_CUDA_GRAPHS)
        # USE_CUDA_GRAPH in ggml-cuda: the engine's streaming step keeps one
        # graph shape across steps, so the capture/replay machinery engages.
        set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
    endif()
endif()
if(LINGBOT_GGML_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

set(LINGBOT_GGML_DIR "${CMAKE_SOURCE_DIR}/third_party/ggml")
if(NOT EXISTS "${LINGBOT_GGML_DIR}/include/ggml.h")
    message(FATAL_ERROR "ggml v1.1.1 submodule is missing. Run: git submodule update --init --recursive")
endif()

add_subdirectory("${LINGBOT_GGML_DIR}" "${CMAKE_BINARY_DIR}/ggml")

if(LINGBOT_GGML_CUDA)
    # After ggml: enabling CUDA here first would define CMAKE_CUDA_ARCHITECTURES
    # (CMake picks a single default), and ggml's own default would never apply.
    # Left to ggml, the build is native (GGML_NATIVE=ON) or, with GGML_NATIVE=OFF,
    # its full list of architectures.
    enable_language(CUDA)
endif()
add_library(lingbot_map2_ggml STATIC
    src/backend.cpp
    src/gguf_loader.cpp
    src/model.cpp
)
if(LINGBOT_GGML_CUDA)
    # exact_attn.cu includes the ggml backend internals to wrap the CUDA backend
    target_sources(lingbot_map2_ggml PRIVATE src/exact_attn.cu)
    # Same device code targets as ggml-cuda: its list lives in its own scope.
    get_target_property(LB_CUDA_ARCHITECTURES ggml-cuda CUDA_ARCHITECTURES)
    if(LB_CUDA_ARCHITECTURES)
        set_property(TARGET lingbot_map2_ggml PROPERTY CUDA_ARCHITECTURES "${LB_CUDA_ARCHITECTURES}")
    endif()
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(lingbot_map2_ggml PRIVATE "${LINGBOT_GGML_DIR}/src")
else()
    target_sources(lingbot_map2_ggml PRIVATE src/exact_attn_stub.cpp)
endif()
target_include_directories(lingbot_map2_ggml PUBLIC include)
target_link_libraries(lingbot_map2_ggml PUBLIC ggml)
if(LINGBOT_GGML_CUDA)
    target_link_libraries(lingbot_map2_ggml PRIVATE CUDA::cudart)
endif()
target_compile_options(lingbot_map2_ggml PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

add_executable(lingbot-map2-cli tools/lingbot-map2-cli.cpp)
target_link_libraries(lingbot-map2-cli PRIVATE lingbot_map2_ggml)

option(LINGBOT_GGML_BUILD_BENCH "Build lingbot-map2-bench (streaming throughput)" ON)
if(LINGBOT_GGML_BUILD_BENCH)
    add_executable(lingbot-map2-bench tools/lingbot-map2-bench.cpp)
    target_link_libraries(lingbot-map2-bench PRIVATE lingbot_map2_ggml)
    target_compile_options(lingbot-map2-bench PRIVATE -Wall -Wextra -Wpedantic)
endif()
