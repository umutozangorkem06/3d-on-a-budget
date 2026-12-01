# Scene 1 on the Jetson Nano 2GB GPU (1 December 2026)

Depth Anything V2 Small on the same 23 photos as [2026-10-20_scene1](../2026-10-20_scene1/) (1512 × 2016 JPEG), on an NVIDIA Jetson Nano 2GB, running on the GPU.

## Setup

- NVIDIA Jetson Nano 2GB Developer Kit, JetPack 4.6 (L4T R32.7.6), Ubuntu 18.04, Python 3.6.9, CUDA 10.2
- onnxruntime-gpu 1.10.0 with the CUDA execution provider (prebuilt Jetson wheel)
- Power mode 5W (`nvpmodel` 5W); the 10W/MAXN mode would be faster but was not available in this session
- Fan fitted, wired Ethernet

The model is exported from the Hugging Face `depth-anything/Depth-Anything-V2-Small-hf` checkpoint to ONNX (opset 15, fixed input `1×3×518×518`) on a laptop, then run on the Jetson with onnxruntime. Pre-processing is done with NumPy and Pillow to match the Hugging Face image processor: resize to 518 × 518 (bicubic), scale to `[0, 1]`, normalise with ImageNet mean and standard deviation.

Each measurement is one `session.run` call. One warm-up inference is run before timing and is not counted, and the first photo of each run is also excluded from the mean. Model and session creation are not included.

### Why onnxruntime and not TensorRT

The depth model is a ViT (DINOv2 backbone). TensorRT 8.2 on JetPack 4.6 fails to parse its ONNX graph (an INT64 constant in a shape subgraph), and onnx-simplifier does not complete on this graph. The onnxruntime CUDA execution provider runs the unmodified ONNX directly, so that is what is used here. This is a different runtime from the PyTorch path used on the laptop and the Raspberry Pi, which should be kept in mind when comparing.

## Timing

Three runs back to back, GPU, 5W:

| Run | Mean (first photo excluded) | Min | Max | All 23 photos |
|---|---:|---:|---:|---:|
| 1 | 1.688 s | 1.684 s | 1.692 s | 38.97 s |
| 2 | 1.684 s | 1.676 s | 1.707 s | 38.74 s |
| 3 | 1.689 s | 1.684 s | 1.693 s | 38.84 s |
| Mean | 1.69 s | | | 38.85 s |

Temperature stayed at 50 °C throughout. The per-photo time is very stable across runs.

## Where this sits

| Hardware | Model | Time per photo |
|---|---|---:|
| Laptop CPU | Depth Anything V2 Small | 0.72 s |
| Kaggle T4 GPU | VGGT-1B | 0.77 s |
| Jetson Nano 2GB GPU | Depth Anything V2 Small | 1.69 s |
| Raspberry Pi 5 CPU | Depth Anything V2 Small | 3.01 s |

The Jetson Nano GPU is about 1.8× faster than the Raspberry Pi 5 CPU and slower than the laptop CPU, at 5W.

## Files

- `run_log.txt`: output of the benchmark script (providers, per-run means, totals, temperature)
- `environment.txt`: device, JetPack/L4T, Python, onnxruntime version and providers, power mode, ONNX and pre-processing details
