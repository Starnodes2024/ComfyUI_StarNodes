# ⭐ Star Face Mixer

Blend several face identities into **one new face** by weight — mix connected
face images and/or saved `.safetensors` face models, then render the mixed
identity onto the base portrait. The output is a normal `IMAGE`, typically
connected to the **`reference_image`** input of ⭐ Star Face Detailer (identity
swap via Qwen Image 2.1 / MOSS Image Edit / Fibo2) or any image-to-image /
reference workflow.

The mix happens in InsightFace embedding space: each source contributes its
ArcFace embedding scaled by its `weight`, the weighted sum is normalized, and
the result is swapped onto the chosen face of the base image with the selected
swap model.

## Inputs

| Widget | Type | Description |
|--------|------|-------------|
| `image` | IMAGE | Base portrait — its face receives the mixed identity (first image of a batch is used) |
| `face_index` | STRING | Which face in the base image (in `faces_order` order) |
| `faces_order` | dropdown | Face ordering for `face_index` (default `large-small`) |
| `swap_model` | dropdown | INSwapper/ReSwapper ONNX model used to render the mixed identity |
| `face_restore` | dropdown | Optional ONNX restore boost (GFPGAN/GPEN/RestoreFormer/codeformer; `none` = off, default GFPGANv1.4) |
| `restore_visibility` | FLOAT | Strength of the restore boost |
| `codeformer_weight` | FLOAT | Fidelity weight for models exposing a `weight` input |
| `interpolation` | dropdown | Upscale interpolation for the restore boost |
| `device` | dropdown | `cpu` (default), `gpu` or `auto` — see ⭐ Star Fast Face Swapper for GPU notes |
| `saved_face_1..4` | dropdown | Saved face model to mix (`none` = unused) |
| `weight_1..4` | FLOAT | Mix weight per slot — `0` disables the slot; relative weights decide the blend (e.g. 0.7/0.3) |

## Optional inputs

| Input | Type | Description |
|-------|------|-------------|
| `source_image_1..4` | IMAGE | Face image per slot — when connected it takes priority over that slot's `saved_face` (the largest face is used) |

## Outputs

| Output | Type | Description |
|--------|------|-------------|
| `IMAGE` | IMAGE | Base image with the mixed face identity — feed into `reference_image` |

## Examples

- `saved_face_1 = Anna`, `weight_1 = 0.7` + `saved_face_2 = Bella`,
  `weight_2 = 0.3` → a face that is 70% Anna, 30% Bella.
- `source_image_1` connected + `saved_face_2` selected → image face blended
  with a saved model.
- One slot only → behaves like the fast swapper (single identity).

## Notes

- At least one slot must be active (weight > 0 with an image or saved face).
- Weights are **relative** — they do not have to sum to 1.0 (`0.7/0.3` and
  `7/3` give the same mix).
- The console logs the exact mix, e.g. `mixing 0.70xAnna + 0.30ximage_2`.
- Mixing uses InsightFace embeddings (`buffalo_l` detection, non-commercial
  license) and the selected swap model — the same licensing notes as the
  ⭐ Star Fast Face Swapper apply.
