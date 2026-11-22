# ⭐ Star Minimax Pi-Flow Option — Help

Fast **pi-H3 DWD** sampling for ⭐ Star Minimax All In One — **no external
node pack needed**. The node loads the LakonLab 2-step / 4-step DWD adapter
from `models/loras`, tells the AIO which sigma schedule to use, and decodes
the video with the adapter's **DWD pixel head instead of the video VAE**.

Everything else in the AIO keeps working: prompt, reference
images/videos/audio, model override, upscale options, audio output
(the audio still decodes through the audio VAE).

## What you need

- A MiniMax H3 diffusion model (as usual in the AIO, e.g. the Singularity
  ref2va checkpoint) — internal dropdown or `model_override`
- The adapter file in `models/loras`:
  - `pi_h3_2step_dwd_adapter_*.safetensors` → use **2 steps**
  - `pi_h3_4step_dwd_adapter_*.safetensors` → use **4 steps**

## Inputs

| Input | Options / default | What it does |
|---|---|---|
| `adapter_name` | dropdown | The pi-H3 DWD adapter from `models/loras`. |
| `adapter_strength` | FLOAT, 1.0 | Adapter strength (LoRA part). |
| `steps` | INT, 4 | Sampling steps — 2 with the 2-step adapter, 4 with the 4-step one. |
| `auto_max_raw_t` | on | Uses the reference schedule's start: **0.93** for 2 steps, **0.96** for 4+. Off = the `max_raw_t` widget. |
| `max_raw_t` | FLOAT, 0.93 | Schedule start when auto is off. |
| `min_raw_t` | FLOAT, 0.0 | Schedule floor (reference: 0.0). |
| `final_step_size_scale` | FLOAT, 0.6 | Last-step size scale (reference: 0.6). |
| `sigma_shift_video` | FLOAT, 12.0 | MiniMaxH3SigmaShift video value. |
| `sigma_shift_audio` | FLOAT, 3.0 | MiniMaxH3SigmaShift audio value. |

## What the AIO does with it

1. **Patches the adapter** onto the diffusion model — Diffusers-keyed
   "set" tensors + LoRA pairs (quantized adapter weights are dequantized
   for their patches), like the piFlow pack's *Load LakonLab Adapter*.
2. **Applies the sigma shift** (12 video / 3 audio), like
   *MiniMaxH3SigmaShift*.
3. **Samples with the pi-Flow schedule** (raw-t grid through the model's
   own shift) using **euler** — a `sampler_name` selection and custom
   SIGMAS are overridden.
4. **Decodes without the video VAE**: the DWD head (its own model,
   loaded/offloaded with the denoiser) decodes the denoiser's final hidden
   states at the last sampling step — the frames leave the node directly,
   saving the heavy video VAE decode. If no DWD pixels are captured the
   AIO falls back to the normal VAE decode with a console warning.

Video mode only. It **can be combined with `remake_settings`** — the Pi-Flow
adapter is applied first and the remake swap/edit LoRA on top, so remakes
also benefit from 2/4-step sampling and the VAE-free decode. Note that the
remake LoRA is a full fine-tune, not a distilled few-step model: 4 steps
usually gives more faithful remakes than 2.

## Credits

Adapter application and the DWD head are self-contained ports of the
Apache-2.0 **ComfyUI-piFlow** pack by Hansheng Chen / Lakonik
(https://github.com/Lakonik/ComfyUI-piFlow), built on ComfyUI's native
Sol-H3 ViT decoder.
