# Scene 1 on the Raspberry Pi 5 CPU (1 December 2026)

Depth Anything V2 Small on the same 23 photos as [2026-10-20_scene1](../2026-10-20_scene1/) (1512 × 2016 JPEG), this time on a Raspberry Pi 5 without the Hailo-8.

## Setup

- Raspberry Pi 5 Model B Rev 1.0, 4 GB RAM, fan fitted, wired Ethernet
- Raspberry Pi OS with desktop (Debian 13 trixie), kernel 6.12.62, `ondemand` governor
- Python 3.13.5, PyTorch 2.14.1 (CPU), transformers 5.19.0, Pillow 12.3.0, 4 threads
- Repository at commit `4836d87`, [depth_batch.py](../../depth_batch.py) unchanged

Each measurement is one `pipe(image)` call, timed with `time.perf_counter()`. It includes pre-processing and resizing the depth map back to the photo size. Model loading is not included, and the first photo of each run is treated as warm-up and left out of the mean.

A Hailo-8 is attached to this Pi but is not used here. Everything runs on the CPU.

## Timing

Three runs back to back, with the desktop session running:

| Run | Mean (first photo excluded) | Min | Max | First photo | All 23 photos |
|---|---:|---:|---:|---:|---:|
| 1 | 2.98 s | 2.95 s | 3.01 s | 2.98 s | 68.43 s |
| 2 | 3.02 s | 3.00 s | 3.06 s | 3.02 s | 69.45 s |
| 3 | 3.02 s | 3.00 s | 3.06 s | 3.02 s | 69.45 s |
| Mean | 3.01 s | | | | 69.11 s |

That is about 4.2 times slower than the laptop CPU (0.72 s per photo).

## Does the desktop matter?

The Pi runs the desktop image rather than Raspberry Pi OS Lite, so I repeated the three runs with the display manager stopped (`sudo systemctl stop lightdm`):

| Run | Mean (first photo excluded) | Min | Max | First photo | All 23 photos |
|---|---:|---:|---:|---:|---:|
| 1 | 3.00 s | 2.97 s | 3.03 s | 2.98 s | 69.00 s |
| 2 | 3.02 s | 3.00 s | 3.03 s | 3.03 s | 69.38 s |
| 3 | 3.00 s | 2.99 s | 3.01 s | 3.02 s | 69.01 s |
| Mean | 3.01 s | | | | 69.13 s |

There is no measurable difference. Stopping the desktop freed about 135 MB of RAM, but the idle desktop uses almost no CPU, and memory is not the limit for this model.

## Temperature and throttling

`vcgencmd measure_temp`, `get_throttled` and `measure_clock arm` were sampled every 2 s during all runs.

| | Start | Peak | `throttled` | CPU clock |
|---|---:|---:|---|---|
| Desktop running | 32.9 °C | 58.7 °C | `0x0` in all 121 samples | 2400 MHz throughout |
| Desktop stopped | 40.0 °C | 60.4 °C | `0x0` in all 120 samples | 2400 MHz throughout |

The Pi never throttled, so the timings are not affected by heat or power. The runs were not separated by a cool-down, and the per-photo time did not drift as the board warmed up.

## Files

- `desktop/` and `no_desktop/`, each with:
  - `run1.txt`, `run2.txt`, `run3.txt`: output of `depth_batch.py`
  - `thermal.txt`: temperature, throttle flag and CPU clock every 2 s
  - `environment.txt`: hardware, library versions and Git commit
