# ⭐ Star Fast Face Detailer

One-image face restorer: detects faces and runs them through a
GFPGAN/GPEN-class **ONNX** restore model — no swap, no source image, no
sampler. Faces are aligned to the FFHQ template the restore models were
trained on, enhanced at the model's native resolution, and pasted back with
a soft blended mask. Shares its model cache with **⭐ Star Fast Face Swapper**.

## Inputs

| Input | Type | Description |
|-------|------|-------------|
| `image` | IMAGE | Image(s) to enhance (batch supported) |
| `restore_model` | dropdown | Any `.onnx` in `models/facerestore_models`. **Default `GFPGANv1.4.onnx`** — best identity/sharpness balance. `none` passes the image through unchanged. Missing known models auto-download |
| `face_index` | STRING | `"all"` (default) or comma-separated indices, e.g. `"0,2"`, ordered per `faces_order` |
| `faces_order` | dropdown | Face ordering before indexing: left-right, right-left, top-bottom, bottom-top, large-small, small-large |
| `max_faces` | INT | Cap on how many faces are processed per image (0 = no limit, default). E.g. `2` restores only the first two faces |
| `det_size` | dropdown | Detector input size: 320 / **640** / 1024. Raise to 1024 for tiny faces in very large images |
| `restore_visibility` | FLOAT | Blend of restored vs original face (1.0 = full restore, lower keeps more original texture/identity) |
| `codeformer_weight` | FLOAT | Fidelity weight for restore models exposing a `weight` input (codeformer.onnx) |
| `device` | dropdown | `cpu` (default), `gpu` or `auto`. GPU needs `onnxruntime-gpu` (NVIDIA) or `onnxruntime-directml` (AMD/Intel/any DX12 GPU) installed manually — uninstall plain `onnxruntime` first |

## Outputs

| Output | Type | Description |
|--------|------|-------------|
| `IMAGE` | IMAGE | Image(s) with faces enhanced; frames without faces pass through unchanged |

## Choosing the model

- `GFPGANv1.4.onnx` — best all-rounder (default)
- `GPEN-BFR-512` — sharpest output, slightly more "repainted" look
- `GPEN-BFR-1024/2048` — for very large faces (600px+); slower
- `RestoreFormer_PP` — most identity-faithful, softer
- `codeformer.onnx` — tunable via `codeformer_weight` (0 = max quality, 1 = max fidelity)

## Notes

- Requires `insightface`/`onnx`/`onnxruntime` (in requirements.txt); uses
  `buffalo_l` detection which auto-downloads to `models/insightface/models`.
- Runs on `CPUExecutionProvider` by default (`device=cpu`); install
  `onnxruntime-gpu` (NVIDIA) or `onnxruntime-directml` (AMD/Intel/any DX12
  GPU) for GPU acceleration, then set `device` to `gpu` or `auto`.
- For big images: `det_size` 1024 catches small faces; GPEN-1024/2048 gives
  more output resolution when faces are large.
- **Licenses**: `buffalo_l` is InsightFace, non-commercial research only;
  `codeformer`/`GPEN` non-commercial; `GFPGAN`/`RestoreFormer` Apache-2.0.
