# Geometry-variant parity (bf16 GGUF, CUDA0, bf16 pool)

Date: 2026-11-30. `convert_lingbot2.py --width W --height H` overrides only the
metadata geometry; weights are bit-exact (gate 1, 1365 tensors each). Gate 3:
`compare_parity.py ../lingbot-map-ggml/example/courthouse --gguf <variant> --width W --height H --self-noise`,
16 frames, keyframe-interval 1. Observed / self-noise pairs per metric.
Re-gated on the CUDA-graphs build (2026-11-30 evening, same engine as
`parity_weights.md`): the prefix rows and the self-noise rows are
digit-identical to the midday gate below; the streaming rows move with the
replayed kernel sequence (as in `parity_weights.md`) and every budget still
holds. The tables show the current-build digits.

## 512x384
```
packed 16 frames from ../lingbot-map-ggml/example/courthouse
RESULT backend=CUDA0 frames=16 image=384x512 depth_mean=0.64703441 pose_values=144

ggml vs python
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00034  0.00053    0.0198   0.0396  0.00110    0.00692    0.00537   0.08719
stream     0.00065  0.00099    0.0523   0.0791  0.00220    0.01540    0.01244   0.09542
all        0.00051  0.00099    0.0396   0.0791  0.00220    0.01116    0.00890   0.09131

python vs python (kernel-numerics noise)
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00046  0.00067    0.0221   0.0396  0.00220    0.00684    0.00517   0.06743
stream     0.00151  0.00185    0.0485   0.0791  0.00080    0.01254    0.01024   0.06133
all        0.00112  0.00185    0.0377   0.0791  0.00220    0.00969    0.00770   0.06438

budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.011, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02509, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.011, all.depth_rel<=0.02
PARITY PASS
```

## 512x320
```
packed 16 frames from ../lingbot-map-ggml/example/courthouse
RESULT backend=CUDA0 frames=16 image=320x512 depth_mean=0.87416536 pose_values=144

ggml vs python
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00054  0.00105    0.0140   0.0280  0.00208    0.00608    0.00507   0.10210
stream     0.00108  0.00139    0.0641   0.0885  0.00230    0.01580    0.01408   0.19801
all        0.00085  0.00139    0.0464   0.0885  0.00230    0.01094    0.00957   0.15005

python vs python (kernel-numerics noise)
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00039  0.00075    0.0140   0.0280  0.00235    0.00458    0.00373   0.09964
stream     0.00118  0.00189    0.0297   0.0396  0.00262    0.01324    0.01128   0.06583
all        0.00088  0.00189    0.0232   0.0396  0.00262    0.00891    0.00750   0.08274

budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01176, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01309, stream.depth_rel<=0.02648, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01309, all.depth_rel<=0.02
PARITY PASS
```

## 512x272
```
packed 16 frames from ../lingbot-map-ggml/example/courthouse
RESULT backend=CUDA0 frames=16 image=272x512 depth_mean=0.89912689 pose_values=144

ggml vs python
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00051  0.00106    0.0280   0.0560  0.00095    0.00558    0.00518   0.09790
stream     0.00189  0.00254    0.0618   0.0885  0.00270    0.01674    0.01539   0.31961
all        0.00138  0.00254    0.0479   0.0885  0.00270    0.01116    0.01028   0.20875

python vs python (kernel-numerics noise)
group     pos RMSE  pos max  rot RMSE  rot max      fov  depth REL  depth MAD  conf MAD
prefix     0.00024  0.00039    0.0221   0.0396  0.00126    0.00427    0.00411   0.07612
stream     0.00070  0.00108    0.0297   0.0485  0.00156    0.01055    0.00954   0.07031
all        0.00053  0.00108    0.0262   0.0485  0.00156    0.00741    0.00682   0.07322

budgets: prefix.pos_rmse<=0.01, prefix.rot_rmse<=0.5, prefix.fov<=0.01, prefix.depth_rel<=0.02, stream.pos_rmse<=0.01, stream.rot_rmse<=0.5, stream.fov<=0.01, stream.depth_rel<=0.02111, all.pos_rmse<=0.01, all.rot_rmse<=0.5, all.fov<=0.01, all.depth_rel<=0.02
PARITY PASS
```

