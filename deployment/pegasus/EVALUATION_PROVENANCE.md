# Pegasus evaluation provenance

[Deployment guide](README.md) · [Runtime reference](RUNTIME.md)

This note records the evidence available for the three real-vehicle runs on April 30, 2026, and describes the camera processing in the later source release.

## ONNX export and runtime

The April 27, 2026 export log records the command below, a successful ONNX graph check, and inspection of the exported input and output shapes in ONNX Runtime.

```bash
python export_onnx.py \
  --ckpt coact_drive/outputs/Coactdrive_wp64/17-17-03/checkpoints/last.ckpt \
  --out pegasus_control/coact_drive_fp32_wp64_op15_v3_token_on.onnx \
  --opset 15
```

The export used FP32, with 10 speed waypoints, 64 route waypoints, and six token-logit outputs. The input and output shapes are listed in the [runtime reference](RUNTIME.md#onnx-contract).

Four archived copies of `coact_drive_fp32_wp64_op15_v3_token_on.onnx` share SHA-256 `e23ec45240f4183fa68b0eed871c5b85a406f4a1c2dca82f1255fdef0ea6f254`. An archived pre-rectification `inference_v3` binary, SHA-256 `760e3a5f54ddd50e2748c65d4aa280b2ae9c778789e633d474ec6db0ff8da7e8`, uses that ONNX filename by default and supports a model-path override. The export log establishes the checkpoint path and output filename. The archived copies establish the hash of the available model file. The three run logs contain CAN and RTK feedback. Their exact executable and ONNX pairing remains unverified.

## Camera preprocessing

The archived pre-rectification source applies a bottom crop of `4.8/16` (30%), bilinear resizing to 448 × 448, and RGB ImageNet normalization. The [CARLA evaluation agent](../../team_code/agent_token_drive_v3.py#L328) uses the same nominal crop ratio, output size, and normalization. The archived image preprocessing applies no correction for camera mounting height or position.

The later released runtime defaults to `ftheta-rectilinear`. Its [CUDA implementation](preprocess_cuda.cu#L98) maps pixels from a virtual pinhole view with a 110° horizontal and approximately 71.08° vertical field of view back into the real camera's F-theta image. It applies the same nominal crop ratio on the rectilinear view. This step aligns lens projection and field of view. The difference in camera mounting position remains.

## Timing

| Quantity | Evidence |
| :--- | :--- |
| CAN/RTK feedback logging | Approximately 19.93 Hz in each April 30 CSV, calculated from the median time between consecutive records. |
| Pegasus CUDA inference | The archived performance note reports about 170 ms per frame (5.9 FPS). The v3 runtime's [inference timer](inference_v3.cpp#L1793) surrounds the inference call. |
| Control-command update rate and camera-to-control latency | Unverified for the three evaluation runs. The available logs provide feedback-sampling timestamps. |
