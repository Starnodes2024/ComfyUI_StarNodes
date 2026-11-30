# ⭐ Star Kandinsky Image SR

Tiled one-step image super-resolution with **Kandinsky ImageSR 2.0** — x2/x4 upscale in a single diffusion step per tile. Because ComfyUI batches are frame sequences, the same node upscales both images and video frame batches (each frame processed independently).

## Setup

1. **Transformer** — download one into `models/diffusion_models/kandinsky-sr/` (subfolders are scanned):
   - `kandinsky_image_sr_2.0_bf16.safetensors` (9.1 GB, best quality)
   - `kandinsky_image_sr_2.0_int8_convrot.safetensors` (5.1 GB, less VRAM)
   from [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI)
2. **VAE** — the standard FLUX.1 `ae.safetensors` in `models/vae/` (most installs already have it)

## Inputs

- **image** — IMAGE batch; every batch entry is processed independently (video frames work)
- **transformer** — the ImageSR checkpoint
- **vae** — FLUX VAE file
- **scale** — `2` or `4`
- **creativity** — 0–8, how much detail the model invents. **4 is the release default**; lower = more faithful to the source, higher = more regenerated detail
- **tile_batch_size** — tiles evaluated together; raise to 2–4 for speed if VRAM allows

## How It Works

Each image is cut into overlapping tiles in low-res space, every tile is bicubic-upscaled to 1024px, encoded with the FLUX VAE, corrected in **one flow step** at the creativity-calibrated timestep by the baked 50-block Kandinsky transformer, decoded, and Hann-blended back. The tile size is fixed at 1024px output (the baked transformer is hard-wired to 128×128 latents).

## Notes

- Speed reference (RTX 4090): ~10–30 s per image at x4 depending on size; x2 is faster. One step per tile, no sampler loop.
- The transformer and VAE stay cached in memory between runs.
- Text-free by design: the model's zero-text conditioning is baked into the checkpoint — no prompt input exists or is needed.
- For video *temporal* super-resolution with the Kandinsky 6.0 VSR model (frame-consistent video upscale), see ⭐ Star Kandinsky VSR (video pipeline).

## Credits & Licenses

Architecture and pipeline adapted from [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) (MIT). Model weights MIT (kandinskylab); single-file conversion by PedroMarinhoDev. FLUX.1 VAE Apache-2.0 (black-forest-labs). Transformer building blocks from `diffusers` (Apache-2.0).
