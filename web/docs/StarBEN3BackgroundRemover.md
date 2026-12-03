# ⭐ Star BEN3 Background Remover

Image background removal with **BEN3** (Background Erase Network) by PramaLLC — a DINOv3 ViT-B/16 encoder with a DPT multi-hypothesis segmentation head. For every image the network produces three mask hypotheses plus quality scores and keeps the best one, which is what makes it noticeably stronger on fine detail (hair, fabric fringes, fur) than single-mask removers. MIT license, batch and video-frame friendly.

## Setup

**Nothing to do** — on first run the node automatically downloads the official weights (~443 MB) from [huggingface.co/PramaLLC/BEN3](https://huggingface.co/PramaLLC/BEN3), converts them to safe `ben3.safetensors` and stores them in `ComfyUI/models/ben3/`. Watch the console for progress; the first execution takes a minute, every run after that is instant.

Everything the model needs is inside the checkpoint (the DINOv3 encoder included) — no other downloads happen at runtime.

**Manual install (optional):** if you prefer, download `ben3.pth` yourself, convert it and drop the result into `models/ben3/` (subfolders are scanned):

```bash
python -c "import torch; from safetensors.torch import save_file; sd = torch.load('ben3.pth', map_location='cpu', weights_only=True); save_file({k: v.contiguous() for k, v in sd.items()}, 'ben3.safetensors', metadata={'format': 'pt'})"
```

The node also loads the original `ben3.pth` directly if present — only the canonical `ben3.safetensors` triggers the auto-download.

## Inputs

- **image** — the image batch. Video frame batches work too: every frame is matted independently, so a frame sequence in produces a transparent sequence out.
- **model** — the checkpoint from `models/ben3/`.
- **use_fp16** *(advanced, default on)* — half precision on CUDA: roughly half the VRAM and much faster. Turn off only if you ever see artifacts.
- **batch_chunk** *(advanced, default 4)* — how many frames go through the network at once. Lower it if you hit VRAM limits on long frame batches.

## Outputs

- **IMAGE** — the foreground as **RGBA**: the alpha channel carries the matte, soft edges included. Feed it straight into Save Image (PNG keeps the transparency) or composite it over anything with an alpha-aware node.
- **MASK** — the foreground mask (1 = foreground), at the input resolution. Use it for inpainting, relighting, refinement — anywhere a mask is needed.

## Notes

- Images are processed at the model's native 1024×1024 internally and the mask is resized back — input resolution doesn't matter, but very small inputs upscale softer edges.
- Speed: ~0.5 s per image at fp16 on a modern GPU, model footprint ~0.5 GB in VRAM.
- The public checkpoint is the multi-hypothesis generator; PramaLLC's commercial "full" model adds a proprietary fusion network and is not part of this release.
- Requires `transformers` with DINOv3 support (ships with current ComfyUI) — including a compatibility shim for transformers 5.x key layout.
