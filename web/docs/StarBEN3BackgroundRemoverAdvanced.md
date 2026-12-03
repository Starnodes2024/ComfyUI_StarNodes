# ⭐ Star BEN3 Background Remover Advanced

BEN3 background removal with an optional **HQ mode** that sharpens mask edges: the image is first upscaled x2 with Kandinsky ImageSR, matted by BEN3 at that higher detail level, then resized back. With `hq_mode` off the node behaves exactly like the basic **⭐ Star BEN3 Background Remover**.

## Why HQ mode helps

BEN3 always works at 1024px internally — for smaller images that means it mats a *blurry bicubic upscale*. HQ mode feeds it real detail instead: Kandinsky ImageSR reconstructs edges and fine structure (hair, fabric fringes, fur) at x2 before matting, so the mask follows detail that plain BEN3 never gets to see. The resize back to 1x then averages the matte into clean anti-aliased edges.

For images already larger than ~1024px the gain is smaller — BEN3 downsamples everything to 1024 internally either way — but the Kandinsky pass still improves edge definition around the 1024px working resolution.

## Setup

Same as the basic node: BEN3 auto-downloads to `models/ben3/` on first use. HQ mode additionally needs:

1. **Kandinsky ImageSR transformer** in `models/diffusion_models/kandinsky-sr/` — see the **⭐ Star Kandinsky Image SR** docs for download links. The quantized W4A8/INT8 files are recommended (2.7/4.5 GB VRAM vs 8.3 GB bf16).
2. **FLUX.1 VAE** (`ae.safetensors`) in `models/vae/` — most installs already have it.

## Inputs

- **image** — the image batch (frame batches work; every frame is upscaled and matted independently — HQ mode on long videos is *slow*, one diffusion upscale per frame).
- **model** — the BEN3 checkpoint.
- **hq_mode** — off: plain BEN3, identical to the basic node. On: Kandinsky x2 + matting pipeline.
- **resize_back** — HQ only. On: image and mask return at the input resolution. Off: keep the x2 outputs — background removal and upscale in a single pass.
- **use_original_pixels** — HQ only. On: the RGBA output is built from your **original image pixels** plus the improved mask, instead of Kandinsky's refined (slightly hallucinated) pixels. At 1x output the pixels are bit-exact; at x2 the original is bicubic-upscaled. Best fidelity when you only want the better matte.
- **transformer / vae** — HQ only: the Kandinsky weights and FLUX VAE.
- **creativity** *(advanced, 4)* — how much detail Kandinsky invents; lower is more faithful, which usually mats better.
- **use_fp16 / batch_chunk** *(advanced)* — BEN3 runtime settings, as in the basic node.
- **tile_batch_size** *(advanced, 1)* — Kandinsky tiles evaluated together; raise for speed if VRAM allows.

## Outputs

- **IMAGE** — RGBA foreground (alpha carries the matte). With `resize_back` off this is the *upscaled* cutout.
- **MASK** — the foreground mask at the matching resolution.

## Notes

- Cost: the x2 upscale is a tiled one-step diffusion pass — expect seconds per frame rather than the half second of plain BEN3. The mask quality difference is most visible on fine edge detail.
- The output image in HQ mode is the Kandinsky-refined image, not the original pixels — if you need the original pixels with the improved matte, use the MASK output with your source image downstream.
