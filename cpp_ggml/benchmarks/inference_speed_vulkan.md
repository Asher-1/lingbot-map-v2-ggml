| engine | backend | weights | KV | model MB | load ms | prefix ms/frame | stream ms/frame (median) | p90 | stream FPS | device peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| ggml | Vulkan0 | bf16 | bf16 | 2683 | 2097 | 27.2 | 49.1 | 55.1 | 20.4 | 11358 |
| ggml | Vulkan0 | f16 | bf16 | 2209 | 2746 | 27.1 | 50.0 | 55.0 | 20.0 | 11833 |
| ggml | Vulkan0 | f32 | bf16 | 4413 | 2944 | 27.8 | 53.7 | 59.4 | 18.6 | 13054 |
| ggml | Vulkan0 | q8_0 | bf16 | 1875 | 1594 | 28.2 | 52.8 | 56.9 | 18.9 | 10303 |
| ggml | Vulkan0 | q6_k | bf16 | 1666 | 1561 | 31.1 | 54.0 | 60.7 | 18.5 | 10091 |
| ggml | Vulkan0 | q8_0-f16h | bf16 | 1399 | 1694 | 28.0 | 50.5 | 62.3 | 19.8 | 9946 |
