# ⭐ Star Fast Face Swapper

Self-contained face swap node — insightface `buffalo_l` detection +
`inswapper_128` (or compatible `.onnx` swap models), optional ONNX face
restore boost. **No external node packs required** — everything runs inside
StarNodes. There is intentionally **no content/safety check**.

## Inputs

### Required

| Input | Type | Description |
|-------|------|-------------|
| `input_image` | IMAGE | Image(s) to swap faces in (batch supported — e.g. video frames) |
| `swap_model` | dropdown | `.onnx` swap model from `models/insightface` or `models/reswapper`. **Default `reswapper_256-1567500.onnx`** (256px output — best for large images). Missing known models auto-download on first use |
| `face_index` | STRING | Target face indices, comma-separated (`"0"`, `"0,1"`). Order per `faces_order` |
| `source_face_index` | STRING | Source face indices from `source_image`; cycles if fewer than targets |
| `faces_order` | dropdown | How target faces are ordered before indexing: left-right, right-left, top-bottom, bottom-top, large-small, small-large |
| `faces_order_source` | dropdown | Same ordering for the source image |
| `max_faces` | INT | Cap on how many `face_index` targets are swapped per image (0 = no limit, default) |
| `detect_gender_input` | dropdown | `no` / `female` / `male` — skip target faces that don't match |
| `detect_gender_source` | dropdown | Gender filter for the source face |
| `face_model` | dropdown | `none` or a saved face model (`.safetensors`). When set, it replaces `source_image` entirely |
| `face_restore` | dropdown | **Default `GFPGANv1.4.onnx`** — best quality/identity balance. `none` disables the boost. Any `.onnx` in `models/facerestore_models` (GPEN-BFR-512/1024/2048, RestoreFormer_PP, codeformer.onnx, …); missing known models auto-download |
| `restore_visibility` | FLOAT | Blend of the restored face over the raw swap (1.0 = full restore) |
| `codeformer_weight` | FLOAT | Fidelity weight fed to restore models that expose a `weight` input (e.g. codeformer.onnx) |
| `interpolation` | dropdown | Upscale interpolation for the restore boost (Bicubic default) |
| `device` | dropdown | `cpu` (default, safest with VRAM-heavy workflows), `gpu` or `auto`. GPU needs `onnxruntime-gpu` (NVIDIA) or `onnxruntime-directml` (AMD/Intel/any DX12 GPU) installed manually — uninstall plain `onnxruntime` first. Big speedup for batches/video |

### Optional

| Input | Type | Description |
|-------|------|-------------|
| `source_image` | IMAGE | Donor image for the face — required unless `face_model` is set |
| `save_face_as` | STRING | If non-empty, saves the selected source face as `<name>.safetensors` into `models/faces` for reuse via `face_model` |

## Outputs

| Output | Type | Description |
|--------|------|-------------|
| `IMAGE` | IMAGE | Image(s) with the requested faces swapped; frames without detected faces pass through unchanged |

## Face models

- **Loads** InsightFace-compatible `.safetensors` face models from
  `models/faces`.
- **Saves** new face models to `models/faces` via `save_face_as`.
- Face analysis is cached by image hash — re-running with the same source
  image skips re-detection.

## Licenses

Downloaded models keep their original licenses: `buffalo_l` and
`inswapper_128` are InsightFace models licensed for **non-commercial
research only** (commercial use requires an InsightFace license);
`codeformer`/`GPEN` are non-commercial; `GFPGAN`/`RestoreFormer` are
Apache-2.0.

## Requirements

`insightface`, `onnx` and `onnxruntime` were added to `requirements.txt`
(already satisfied in this install). Detection and swapping run on
`CPUExecutionProvider` by default (`device=cpu`); install
`onnxruntime-gpu` (NVIDIA) or `onnxruntime-directml` (AMD/Intel/any DX12
GPU) manually for GPU acceleration — set `device` to `gpu` or `auto` then.

Face analysis (`buffalo_l`) auto-downloads to `models/insightface/models`
on first use via insightface itself.

## Recommended settings for large images (≥ 2 MP)

The defaults are tuned for exactly this case:

- `swap_model`: **reswapper_256-1567500.onnx** — its 256px face output holds
  up far better than the 128px inswapper when the swapped face occupies
  several hundred pixels.
- `face_restore`: **GFPGANv1.4.onnx** with `restore_visibility` 1.0 — recovers
  the sharpness the swap loses; the difference is very visible on big images.
  If identity drifts too much, lower `restore_visibility` to ~0.7 or try
  RestoreFormer_PP (more identity-faithful, slightly softer).
- `interpolation`: **Bicubic** — best antialiasing for the 256→512 upscale.
- `faces_order`: `large-small` so index 0 is always the main face.
- `codeformer_weight` only affects `codeformer.onnx` (0.5 = balanced).

## Notes

- Only **`.onnx`** restore models are supported (GPEN, codeformer.onnx).
  `.pth` restore models (e.g. GFPGANv1.4.pth) are not listed — they need
  heavy architecture code that doesn't ship with insightface.
- `swap_model` is `INSwapper`-compatible only (inswapper_128, reswapper
  variants). HyperSwap models use a different architecture and are not
  supported.
- Multi-face: `"face_index": "0,1"` swaps the two largest faces (with
  `large-small`); each target face consumes the next source face, cycling
  back to the first when exhausted.
- The gender filter uses the buffalo_l gender/age head; treat it as a
  heuristic on stylized images.
