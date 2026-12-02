# ⭐ Star Kandinsky Image SR

Tiled one-step image super-resolution with **Kandinsky ImageSR 2.0** — x1/x2/x4 upscale or refinement in a single diffusion step per tile. Because ComfyUI batches are frame sequences, the same node upscales both images and video frame batches (each frame processed independently).

## Setup

1. **Transformer** — download one file into `models/diffusion_models/kandinsky-sr/` (subfolders are scanned). Pick by VRAM — quality differences are small:

   | File | Download | VRAM | Notes |
   |---|---|---|---|
   | **W4A8 ConvRot** (2.3 GB) | [kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot) | ~2.7 GB | smallest, quality still close to bf16 |
   | **INT8 ConvRot** (5.1 GB) | [kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) | ~4.5 GB | the sweet spot — visually transparent |
   | **bf16** (9.1 GB) | [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI) (single files in ComfyUI layout) | ~8.3 GB | reference quality |

   The quantized ConvRot files run **natively quantized** through comfy-kitchen's kernels (shipped with recent ComfyUI) — the weights stay packed in VRAM instead of being expanded, which is where the savings come from. Get the file named `Kandinsky-ImageSR-2.0-*.safetensors` from the official repos. Prefer the current (28 Nov 2026) packaging: it adds the x1 refinement timesteps — the official quantized files and `*_new` conversions carry it, older conversions upscale x2/x4 only.

2. **VAE** — the standard FLUX.1 `ae.safetensors` in `models/vae/` (most installs already have it; e.g. from [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors)). Do **not** use the Kandinsky 3D video VAE — it is incompatible with this pipeline.

## Inputs

- **image** — IMAGE batch; every batch entry is processed independently (video frames work). RGBA inputs are converted to RGB automatically.
- **transformer** — the ImageSR checkpoint
- **vae** — FLUX VAE file
- **scale** — `2x` (default), `1x`, `1x HQ` or `4x`. **1x** is a direct native-resolution refinement pass (denoise without upscale, needs the 28 Nov 2026 weights); **1x HQ** runs the trained 2x pipeline and downsamples back with an antialiased bicubic — slower, slightly better refinement quality
- **creativity** — 0–8, how much detail the model invents. **4 is the release default**; lower = more faithful to the source, higher = more regenerated detail
- **tile_batch_size** — tiles evaluated together; raise to 2–4 for speed if VRAM allows

## How It Works

Each image is cut into overlapping tiles in low-res space, every tile is bicubic-upscaled to 1024px, encoded with the FLUX VAE, corrected in **one flow step** at the creativity-calibrated timestep by the baked 50-block Kandinsky transformer, decoded, and Hann-blended back. The tile size is fixed at 1024px output (the baked transformer is hard-wired to 128×128 latents).

## Notes

- Speed reference (RTX 4090): ~10–30 s per image at x4 depending on size; x2 is faster. One step per tile, no sampler loop.
- The transformer and VAE stay cached in memory between runs.
- Text-free by design: the model's zero-text conditioning is baked into the checkpoint — no prompt input exists or is needed.
- Old workflows with a numeric scale value need the scale re-picked once after updating (the selector is label-based now).
- For video *temporal* super-resolution with the Kandinsky 6.0 VSR model (frame-consistent video upscale), see ⭐ Star Kandinsky VSR (video pipeline).

## Credits & Licenses

Architecture, pipeline and quantized-runtime loading adapted from [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) (MIT). Model weights MIT (kandinskylab); single-file conversion by PedroMarinhoDev. FLUX.1 VAE Apache-2.0 (black-forest-labs). Transformer building blocks from `diffusers` (Apache-2.0).
