| engine | backend | weights | KV | model MB | load ms | prefix ms/frame | stream ms/frame (median) | p90 | stream FPS | device peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| ggml | CUDA0 | bf16 | bf16 | 2683 | 3398 | 44.8 | 122.8 | 123.7 | 8.1 | 11149 |
| ggml | CUDA0 | q8_0 | bf16 | 1875 | 1219 | 40.2 | 122.5 | 125.1 | 8.2 | 10306 |
| ggml | CUDA0 | q6_k | bf16 | 1666 | 1162 | 41.7 | 124.0 | 124.9 | 8.1 | 10061 |
| ggml | CUDA0 | q4_k | bf16 | 1443 | 1013 | 40.7 | 122.4 | 124.1 | 8.2 | 9786 |
