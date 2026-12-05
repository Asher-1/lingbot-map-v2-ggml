| engine | backend | weights | KV | model MB | load ms | prefix ms/frame | stream ms/frame (median) | p90 | stream FPS | device peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| ggml | CUDA0 | bf16 | bf16 | 2683 | 1662 | 49.2 | 130.0 | 136.5 | 7.7 | 11056 |
| ggml | CUDA0 | f16 | bf16 | 2209 | 5607 | 45.8 | 130.6 | 140.9 | 7.7 | 11535 |
| ggml | CUDA0 | f32 | bf16 | 4413 | 9557 | 70.8 | 164.3 | 172.6 | 6.1 | 12913 |
| ggml | CUDA0 | q8_0 | bf16 | 1875 | 1984 | 46.1 | 128.0 | 134.6 | 7.8 | 10313 |
| ggml | CUDA0 | q6_k | bf16 | 1666 | 1997 | 45.3 | 129.6 | 140.8 | 7.7 | 10052 |
| ggml | CUDA0 | q4_k | bf16 | 1443 | 1214 | 46.1 | 132.1 | 144.7 | 7.6 | 9814 |
| pytorch | cuda | bf16-autocast | bf16 | 4413 | 14170 | 27.5 | 68.1 | 77.4 | 14.7 | 13474 |
