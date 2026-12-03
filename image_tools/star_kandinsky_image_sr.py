"""Star Kandinsky Image SR - tiled one-step image super-resolution with Kandinsky ImageSR 2.0.

Architecture and pipeline adapted from kandinskylab's kandinsky-image-sr
(https://github.com/kandinskylab/kandinsky-image-sr), MIT License,
Copyright (c) 2026 kandinskylab - see the attribution notice at the bottom of this file.
The transformer building blocks come from the installed `diffusers` library
(Kandinsky5 modules, Apache-2.0). Model weights are MIT-licensed (kandinskylab);
the single-file checkpoints converted by PedroMarinhoDev keep the released parameter
names and load directly.

Pipeline: pad to tile grid -> bicubic-upscale each tile to 1024px -> FLUX VAE encode ->
one-step flow correction at the creativity-calibrated timestep -> decode -> Hann-blend.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

import folder_paths
import comfy.utils

# ---------------------------------------------------------------------------
# Model architecture (adapted from kandinsky-image-sr, MIT)
# ---------------------------------------------------------------------------

from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5Modulation,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
    fractal_flatten,
    fractal_unflatten,
)


class _BakedBlock(nn.Module):
    """Kandinsky 5 visual block with the zero-text cross-attention baked into a table.

    baked_modulation: the 28 Nov 2026 packaging pre-computes each block's (shift, scale, gate)
    for attention and feed-forward into a per-timestep table [T, 6*model_dim] and drops the
    modulation MLP; the earlier packaging keeps the MLP."""

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int, num_timesteps: int,
                 baked_modulation: bool = False) -> None:
        super().__init__()
        if baked_modulation:
            self.visual_modulation = None
            self.register_buffer("visual_modulation_table",
                                 torch.zeros(num_timesteps, 6 * model_dim, dtype=torch.float32))
        else:
            self.visual_modulation = Kandinsky5Modulation(time_dim, model_dim, 9)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32))

    def forward(self, visual_embed, time_embed, rope, timestep_indices):
        if self.visual_modulation is not None:
            self_attn_params, _, ff_params = torch.chunk(
                self.visual_modulation(time_embed).unsqueeze(dim=1), 3, dim=-1
            )
            shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
            ff_shift, ff_scale, ff_gate = torch.chunk(ff_params, 3, dim=-1)
        else:
            rows = self.visual_modulation_table.index_select(0, timestep_indices)  # [B, 6*d]
            parts = torch.chunk(rows, 6, dim=-1)
            shift, scale, gate = (p.unsqueeze(1) for p in parts[:3])
            ff_shift, ff_scale, ff_gate = (p.unsqueeze(1) for p in parts[3:])
        visual_out = (
            self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()
        ).type_as(visual_embed)
        visual_out = self.self_attention(visual_out, rotary_emb=rope, sparse_params=None)
        visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

        baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1)
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        visual_out = (
            self.feed_forward_norm(visual_embed.float()) * (ff_scale.float() + 1.0) + ff_shift.float()
        ).type_as(visual_embed)
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + ff_gate.float() * visual_out.float()).type_as(visual_embed)


class BakedImageSRTransformer(nn.Module):
    """Kandinsky ImageSR DiT with zero-text conditioning baked for fixed timesteps."""

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size=(1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims=(32, 48, 48),
        baked_timesteps=(0.15, 0.244),
        baked_latent_size: int = 128,
        baked_modulation: bool = False,
    ) -> None:
        super().__init__()
        head_dim = sum(axes_dims)
        self.patch_size = patch_size
        self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)

        self.visual_embeddings = Kandinsky5VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(tuple(axes_dims))
        self.visual_transformer_blocks = nn.ModuleList(
            [_BakedBlock(model_dim, time_dim, ff_dim, head_dim, len(self.baked_timesteps), baked_modulation)
             for _ in range(num_visual_blocks)]
        )
        self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, tuple(patch_size))
        self.register_buffer(
            "time_embed_table", torch.zeros(len(self.baked_timesteps), time_dim, dtype=torch.float32)
        )

    def _timestep_indices(self, timestep: torch.Tensor) -> torch.Tensor:
        requested = timestep.float() / 1000.0
        available = torch.tensor(self.baked_timesteps, device=timestep.device, dtype=torch.float32)
        distance, indices = (requested[:, None] - available[None]).abs().min(dim=1)
        if bool((distance > 1e-6).any()):
            raise ValueError("timestep not baked")
        return indices

    def forward(self, hidden_states, timestep, visual_rope_pos, scale_factor=(1.0, 1.0, 1.0)):
        timestep_indices = self._timestep_indices(timestep)
        time_embed = self.time_embed_table.index_select(0, timestep_indices)
        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(visual_shape, visual_rope_pos, scale_factor)
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape, block_mask=False)
        for block in self.visual_transformer_blocks:
            visual_embed = block(visual_embed, time_embed, visual_rope, timestep_indices)
        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=False)
        return self.out_layer(visual_embed, None, time_embed)


# ---------------------------------------------------------------------------
# Tiling (adapted from kandinsky-image-sr, MIT)
# ---------------------------------------------------------------------------

def _tile_positions(length: int, tile: int, stride: int) -> List[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def _pad_to_min_tile(image: torch.Tensor, tile: int):
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def _boundary_window(height: int, width: int, *, top: bool, bottom: bool,
                     left: bool, right: bool, device: torch.device) -> torch.Tensor:
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2:] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2:] = 1.0
    return wy[:, None] * wx[None, :]


# Creativity level 0-8 -> flow timestep, per scale factor (from the release).
CREATIVITY_TIMESTEPS = {
    1: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

# native 1x creativity ladder for the 28 Nov 2026 packaging (needs its x1 range 0.005-0.118)
CREATIVITY_TIMESTEPS_X1 = (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118)

# baked timestep tables by row count: 19 = 25 Nov 2026 (x2/x4), 26 = 28 Nov 2026 (adds x1)
KNOWN_TIMESTEPS = {
    19: [0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278,
         0.3, 0.312, 0.346, 0.38],
    26: [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
         0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38],
}

VAE_SCALING = 0.3611
TILE_SIZE = 1024          # the baked transformer is fixed to 128x128 latents (1024 px / 8)
OVERLAP = 0.25


# ---------------------------------------------------------------------------
# Model loading / caching
# ---------------------------------------------------------------------------

_CACHE: Dict[str, Any] = {}


def _find_file(folder: str, name: str) -> str:
    path = folder_paths.get_full_path(folder, name)
    if path is None:
        cand = os.path.join(folder_paths.models_dir, folder, name)
        if os.path.isfile(cand):
            path = cand
    if path is None:
        # allow subfolders (e.g. diffusion_models/kandinsky-sr/...)
        root = os.path.join(folder_paths.models_dir, folder)
        for dirpath, _, files in os.walk(root):
            if name in files:
                path = os.path.join(dirpath, name)
                break
    if path is None:
        raise FileNotFoundError(f"{name} not found in models/{folder} (including subfolders)")
    return path


def _scan_transformers() -> List[str]:
    root = os.path.join(folder_paths.models_dir, "diffusion_models")
    found = []
    if os.path.isdir(root):
        for dirpath, _, files in os.walk(root):
            for fn in sorted(files):
                if "image_sr" in fn.lower() and fn.endswith(".safetensors"):
                    rel = os.path.relpath(os.path.join(dirpath, fn), root)
                    found.append(rel.replace(os.sep, "/"))
    try:
        for fn in folder_paths.get_filename_list("diffusion_models"):
            # normalize the same way as the walk above: on Windows folder_paths
            # reports backslash separators, which otherwise defeat the dedup and
            # every file shows up twice in the dropdown
            fn = fn.replace(os.sep, "/")
            if "image_sr" in fn.lower() and fn not in found:
                found.append(fn)
    except Exception:
        pass
    return sorted(found) or ["kandinsky_image_sr_2.0_bf16.safetensors"]



# ---------------------------------------------------------------------------
# ComfyUI quantized-checkpoint support (int8 convrot)
# ---------------------------------------------------------------------------
# ComfyUI's *_convrot checkpoints store int8 weights plus per-row scales; the
# weights were rotated with a block-Hadamard transform before quantization
# (sharper distribution -> less error). The rotation is orthogonal, so the
# original weight is recovered exactly by rotating back. Implemented
# independently here - the Hadamard rotation is a well-known technique.

_HADAMARD_CACHE: Dict[tuple, torch.Tensor] = {}


def _hadamard(size: int, device: torch.device) -> torch.Tensor:
    key = (size, str(device))
    h = _HADAMARD_CACHE.get(key)
    if h is not None:
        return h
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32, device=device)
    h = h4
    n = 4
    while n < size:
        h = torch.kron(h, h4)
        n *= 4
    h = h / math.sqrt(size)
    _HADAMARD_CACHE[key] = h
    return h


def _dequant_one(qweight: torch.Tensor, scale: torch.Tensor,
                 convrot: bool, groupsize: int,
                 device: torch.device) -> torch.Tensor:
    """Recover the original fp32 weight from int8+scale (+optional rotation).
    Runs on the GPU when available - the rotation is heavy on CPU."""
    q = qweight.to(device=device, dtype=torch.float32)
    s = scale.to(device=device, dtype=torch.float32)
    w = q * s
    if convrot:
        out_f, in_f = w.shape
        if in_f % groupsize:
            raise ValueError(
                f"convrot weight {tuple(w.shape)} not divisible by group size {groupsize}")
        h = _hadamard(groupsize, device)          # orthogonal, self-inverse
        w = w.reshape(out_f, in_f // groupsize, groupsize)
        w = torch.matmul(w, h)                    # rotate back to the original basis
        w = w.reshape(out_f, in_f)
    return w.to(torch.bfloat16).cpu()


def _dequantize_state_dict(sd: Dict[str, torch.Tensor],
                           device: torch.device) -> Dict[str, torch.Tensor]:
    """Expand ComfyUI-quantized entries (weight + weight_scale + comfy_quant)
    back into plain fp weights. Passes non-quantized checkpoints through
    unchanged."""
    quant_keys = [k for k in sd if k.endswith(".comfy_quant")]
    if not quant_keys:
        return sd
    import json as _json
    out = dict(sd)
    n_convrot = 0
    for qk in quant_keys:
        base = qk[: -len(".comfy_quant")]
        meta = _json.loads(bytes(sd[qk].flatten().tolist()).decode("utf-8"))
        fmt = meta.get("format")
        if fmt != "int8_tensorwise":
            raise ValueError(
                f"unsupported quantization format '{fmt}' on {base} "
                "(only int8_tensorwise is implemented)")
        wkey = base + ".weight"
        skey = base + ".weight_scale"
        convrot = bool(meta.get("convrot"))
        groupsize = int(meta.get("convrot_groupsize", 256))
        out[wkey] = _dequant_one(sd[wkey], sd[skey], convrot, groupsize, device)
        n_convrot += int(convrot)
        del out[qk]
        if skey in out:
            del out[skey]
    print(f"[StarKandinskySR] dequantized {len(quant_keys)} int8 tensors "
          f"({n_convrot} convrot) to bf16")
    return out


# ---------------------------------------------------------------------------
# W4A8 ConvRot native runtime (adapted from kandinsky-image-sr's quantization.py, MIT)
# ---------------------------------------------------------------------------
# W4A8 ConvRot checkpoints pack the block projections as 4-bit weights (two nibbles
# per int8 byte) decoded through a 16-entry codebook with per-group fp8 scales and
# per-channel fp32 scales, activations quantized to int8 at runtime. Kept packed in
# VRAM (~4x smaller than bf16) and run through comfy-kitchen's INT8 GEMM kernels.

W4A8_FORMAT = "asym_w4a8_int8"
_CONVROT_GROUP_SIZES = (4, 16, 64, 256, 1024)


def _sniff_quant_format(path: str):
    """The first comfy_quant marker of a quantized checkpoint as a dict, or None."""
    import json as _json
    from safetensors import safe_open
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = [k for k in f.keys() if k.endswith(".comfy_quant")]
            if not keys:
                return None
            marker = f.get_tensor(keys[0])
        return _json.loads(bytes(marker.flatten().tolist()))
    except Exception:
        return None


def _has_comfy_kitchen() -> bool:
    try:
        import comfy_kitchen  # noqa: F401
        return True
    except ImportError:
        return False


class _ConvRotLinear(nn.Linear):
    """Pin the fallback backend on torch builds without the CUDA 13 kernels
    (mirrors the reference fallback in kandinsky-image-sr)."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        from comfy_kitchen import registry
        with registry.use_backend(self.backend):
            return super().forward(input)


def _keep_fp32_name(name: str) -> bool:
    return any("modulation" in part or part in ("time_embed_table", "xattn_bias_table")
               for part in name.split("."))


def _read_convrot_weight(state, layer: str, value: torch.Tensor, shape, quant: dict,
                         device: torch.device):
    """Validate one ConvRot-quantized weight and wrap it for the quantized runtime.
    W4A8 packs two 4-bit weight indices per int8 byte; int8_tensorwise keeps the
    full-shape int8 weight with per-row fp32 scales."""
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout
    n, k = shape
    group = quant.get("convrot_groupsize", 256)
    if (value.dtype != torch.int8 or quant.get("convrot") is not True
            or type(group) is not int or group not in _CONVROT_GROUP_SIZES or k % group):
        raise ValueError(f"invalid W4A8 ConvRot weight or rotation group for {layer}")
    group_size = quant.get("group_size")
    relative = state.get_tensor(f"{layer}.weight_s_rel")
    channel = state.get_tensor(f"{layer}.weight_s_channel")
    codebook = state.get_tensor(f"{layer}.weight_codebook")
    if (value.shape != (n, k // 2)
            or type(group_size) is not int or group_size < 4
            or (16 % group_size and group_size % 16)
            or k % 16 or k % group_size
            or relative.shape != (n, k // group_size)
            or relative.dtype not in (torch.float8_e4m3fn, torch.float32)
            or channel.shape != (n,) or channel.dtype != torch.float32
            or codebook.shape != (16,) or codebook.dtype != torch.float32
            or not torch.isfinite(relative.float()).all()
            or not ((channel > 0) & torch.isfinite(channel)).all()
            or not torch.isfinite(codebook).all()):
        raise ValueError(f"invalid W4A8 ConvRot weight or scales for {layer}")
    params = AsymW4A8Int8Layout.Params(
        scale=relative.to(device),
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(shape),
        s_channel=channel.to(device),
        codebook=codebook.to(device),
        group_size=group_size,
        convrot_groupsize=group,
    )
    return value.to(device), "AsymW4A8Int8Layout", params


def _read_int8_weight(state, layer, value, shape, group, device):
    n, k = shape
    scale = state.get_tensor(f"{layer}.weight_scale")
    if (value.dtype != torch.int8
            or value.shape != shape
            or scale.dtype != torch.float32
            or scale.shape not in ((n,), (n, 1))
            or not ((scale > 0) & torch.isfinite(scale)).all()):
        raise ValueError(f"invalid INT8 ConvRot weight or scales for {layer}")
    from comfy_kitchen.tensor import TensorWiseINT8Layout
    params = TensorWiseINT8Layout.Params(
        scale=scale.reshape(-1, 1).to(device),
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(shape),
        convrot=True,
        convrot_groupsize=group,
    )
    return value.to(device), "TensorWiseINT8Layout", params


def _load_convrot_transformer(path: str, device: torch.device):
    """Native ConvRot runtime (W4A8 or int8): the quantized weights stay packed in VRAM
    and the block projections dispatch through comfy-kitchen's quantized GEMM kernels.
    Requires comfy-kitchen (present in recent ComfyUI installations)."""
    import json as _json
    from safetensors import safe_open
    try:
        from comfy_kitchen import registry
        from comfy_kitchen.tensor import QuantizedTensor
    except ImportError as error:
        raise ImportError(
            "[StarKandinskySR] W4A8 ConvRot weights need the comfy-kitchen package for their "
            "quantized runtime (shipped with recent ComfyUI). Alternatively use the bf16 or "
            "int8 convrot transformer files.") from error
    try:
        from accelerate import init_empty_weights
    except ImportError as error:
        raise ImportError("[StarKandinskySR] W4A8 ConvRot loading needs the accelerate package") from error

    with safe_open(path, framework="pt", device="cpu") as state:
        file_meta = dict(state.metadata() or {})
        keys = set(state.keys())

        # config: the official file carries the diffusers transformer config; the shape-derived
        # fallback covers stripped metadata like everywhere else in this loader
        meta_cfg = _json.loads(file_meta.get("kandinsky-imagesr.transformer_config", "{}"))
        if "visual_transformer_blocks.0.xattn_bias_table" not in keys:
            raise ValueError("transformer checkpoint missing the baked xattn bias table")
        rows = state.get_slice("visual_transformer_blocks.0.xattn_bias_table").get_shape()[0]
        if rows not in KNOWN_TIMESTEPS:
            raise ValueError(
                f"transformer has {rows} baked timesteps, which is neither known packaging "
                f"(19: 25 Nov 2026, 26: 28 Nov 2026)")
        timesteps = tuple(meta_cfg.get("baked_timesteps") or KNOWN_TIMESTEPS[rows])
        if len(timesteps) != rows:
            raise ValueError("baked_timesteps metadata disagrees with the weights")
        baked_modulation = bool(meta_cfg.get("baked_visual_modulation",
                                "visual_transformer_blocks.0.visual_modulation_table" in keys))
        cfg = dict(
            in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2),
            model_dim=2560, ff_dim=10240, num_visual_blocks=50, axes_dims=(32, 48, 48),
            baked_latent_size=128,
        )
        cfg.update({k: (tuple(v) if isinstance(v, list) else v)
                    for k, v in meta_cfg.items() if k in cfg})
        cfg["model_dim"] = state.get_slice("visual_embeddings.in_layer.weight").get_shape()[0]
        cfg["ff_dim"] = state.get_slice("visual_transformer_blocks.0.feed_forward.in_layer.weight").get_shape()[0]
        cfg["num_visual_blocks"] = len({k.split(".")[1] for k in keys
                                        if k.startswith("visual_transformer_blocks.")})

        # quantized layers and their per-layer metadata
        layers = {}
        for key in keys:
            if not key.endswith(".comfy_quant"):
                continue
            layer = key[:-len(".comfy_quant")]
            marker = state.get_tensor(key)
            if marker.dtype != torch.uint8 or marker.ndim != 1 or marker.numel() > 4096:
                raise ValueError(f"invalid ConvRot metadata for {layer}")
            quant = _json.loads(bytes(marker.tolist()))
            if quant.get("format") not in (W4A8_FORMAT, "int8_tensorwise"):
                raise ValueError(
                    f"unsupported quantization format {quant.get('format')!r} on {layer}")
            if quant.get("convrot") is not True:
                raise ValueError(f"{layer} is quantized without the ConvRot rotation - "
                                 "use the bf16 weights or a convrot checkpoint")
            layers[f"{layer}.weight"] = quant
        if not layers:
            raise ValueError("no quantized layers found in the checkpoint")
        fmts = {q["format"] for q in layers.values()}
        if len(fmts) > 1:
            raise ValueError(f"mixed quantization formats in one checkpoint: {sorted(fmts)}")

        with init_empty_weights(include_buffers=False):
            model = BakedImageSRTransformer(baked_timesteps=timesteps,
                                            baked_modulation=baked_modulation, **cfg)
        expected = model.state_dict()

        # torch cu12x builds lack the CUDA 13 kernels: pin the reference backend on
        # those layers (on cu13+ the fast native path is used, no wrapper needed)
        cuda_version = torch.version.cuda
        use_reference = bool(cuda_version and int(cuda_version.split(".")[0]) < 13
                             and registry.is_available("cuda"))

        tensors = {}
        for name, reference in expected.items():
            if name in layers:
                layer = name[:-len(".weight")]
                quant = layers[name]
                value = state.get_tensor(name)
                if quant["format"] == W4A8_FORMAT:
                    data, layout, params = _read_convrot_weight(state, layer, value, reference.shape,
                                                                quant, device)
                else:
                    group = quant.get("convrot_groupsize", 256)
                    if (type(group) is not int or group not in _CONVROT_GROUP_SIZES
                            or reference.shape[1] % group):
                        raise ValueError(f"invalid INT8 ConvRot rotation group for {layer}")
                    data, layout, params = _read_int8_weight(state, layer, value,
                                                             tuple(reference.shape), group, device)
                tensors[name] = nn.Parameter(QuantizedTensor(data, layout, params),
                                             requires_grad=False)
                if use_reference and device.type == "cuda":
                    backend = ("triton" if registry.is_available("triton") else "eager")
                    linear = model.get_submodule(layer)
                    replacement = _ConvRotLinear(
                        linear.in_features, linear.out_features,
                        bias=linear.bias is not None, device="meta")
                    replacement.backend = backend
                    model.set_submodule(layer, replacement)
            else:
                if name not in keys:
                    raise ValueError(f"transformer checkpoint missing key {name}")
                value = state.get_tensor(name)
                if value.shape != reference.shape:
                    raise ValueError(f"unexpected tensor shape for {name}: "
                                     f"{tuple(value.shape)} vs {tuple(reference.shape)}")
                tensors[name] = value.to(device=device,
                                         dtype=torch.float32 if _keep_fp32_name(name) else torch.bfloat16)

        model.load_state_dict(tensors, strict=True, assign=True)

    model = model.to(device=device).eval().requires_grad_(False)
    model.has_x1 = min(model.baked_timesteps) <= 0.05 + 1e-6
    fmt_label = "W4A8" if fmts == {W4A8_FORMAT} else "INT8"
    print(f"[StarKandinskySR] transformer loaded: {os.path.basename(path)} "
          f"({fmt_label} ConvRot quantized runtime, {len(timesteps)} timesteps, "
          f"{'baked modulation' if baked_modulation else 'modulation MLP'}"
          f"{', x1' if model.has_x1 else ''})")
    return model


def _load_transformer(name: str, device: torch.device):
    key = f"transformer:{name}"
    if key in _CACHE:
        return _CACHE[key]
    path = _find_file("diffusion_models", name)
    quant_meta = _sniff_quant_format(path)
    if quant_meta and quant_meta.get("convrot") is True:
        fmt = quant_meta.get("format")
        if fmt in (W4A8_FORMAT, "int8_tensorwise"):
            if fmt == W4A8_FORMAT or _has_comfy_kitchen():
                model = _load_convrot_transformer(path, device)
                _CACHE[key] = model
                return model
            # int8 without comfy-kitchen: the dequantize path below still runs it
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    sd = _dequantize_state_dict(sd, device)
    # architecture + baked timesteps travel in the converted file's metadata
    import json as _json
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        file_meta = dict(f.metadata() or {})
    arch = _json.loads(file_meta.get("architecture", "{}"))
    # baked timestep tables by their row count: 19 = the 25 Nov 2026 packaging (x2/x4 only),
    # 26 = the 28 Nov 2026 packaging (adds the x1 range 0.005-0.118). Metadata wins when present;
    # the row count is the fallback for files whose metadata was stripped (the release's own files).
    rows = int(sd["visual_transformer_blocks.0.xattn_bias_table"].shape[0])
    if rows not in KNOWN_TIMESTEPS:
        raise ValueError(
            f"transformer has {rows} baked timesteps, which is neither known packaging "
            f"(19: 25 Nov 2026, 26: 28 Nov 2026)")
    timesteps = tuple(_json.loads(file_meta.get("baked_timesteps", "null")) or KNOWN_TIMESTEPS[rows])
    if len(timesteps) != rows:
        raise ValueError(f"baked_timesteps metadata ({len(timesteps)} entries) disagrees with the weights ({rows} rows)")
    # the 28 Nov 2026 packaging bakes the modulation MLP into per-timestep tables and drops the MLP
    baked_modulation = "visual_transformer_blocks.0.visual_modulation_table" in sd
    cfg = dict(
        in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2),
        model_dim=2560, ff_dim=10240, num_visual_blocks=50, axes_dims=(32, 48, 48),
        baked_latent_size=128,
    )
    cfg.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in arch.items() if k in cfg})
    cfg.pop("visual_cond", None)
    # the weights are authoritative: widths and depth come from the tensor shapes, which also
    # covers files whose metadata was rewritten or stripped
    cfg["model_dim"] = int(sd["visual_embeddings.in_layer.weight"].shape[0])
    cfg["ff_dim"] = int(sd["visual_transformer_blocks.0.feed_forward.in_layer.weight"].shape[0])
    cfg["num_visual_blocks"] = len({k.split(".")[1] for k in sd if k.startswith("visual_transformer_blocks.")})
    model = BakedImageSRTransformer(baked_timesteps=timesteps, baked_modulation=baked_modulation, **cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("xattn") or "table" not in m]
    really_missing = [m for m in missing if "time_embed_table" not in m and "xattn_bias_table" not in m]
    if really_missing:
        raise ValueError(f"transformer checkpoint missing keys: {really_missing[:5]} ... ({len(really_missing)} total)")
    if unexpected:
        raise ValueError(f"transformer checkpoint has unexpected keys: {unexpected[:5]} ... ({len(unexpected)} total)")
    model = model.to(dtype=torch.bfloat16, device=device).eval().requires_grad_(False)
    # modulation tables must stay fp32 even in low-precision runs
    for mod in model.modules():
        if isinstance(mod, (Kandinsky5Modulation,)):
            mod.float()
    model.time_embed_table.data = model.time_embed_table.data.float()
    for block in model.visual_transformer_blocks:
        block.xattn_bias_table.data = block.xattn_bias_table.data.float()
        if getattr(block, "visual_modulation_table", None) is not None:
            block.visual_modulation_table.data = block.visual_modulation_table.data.float()
    # x1 only exists in the 28 Nov 2026 packaging: its table runs 0.005-0.118 and the low end
    # is the marker (0.118 also appears in the x2 table, so it cannot identify x1 on its own)
    model.has_x1 = min(model.baked_timesteps) <= 0.05 + 1e-6
    _CACHE[key] = model
    print(f"[StarKandinskySR] transformer loaded: {name} "
          f"({len(timesteps)} timesteps, {'baked modulation' if baked_modulation else 'modulation MLP'}"
          f"{', x1' if model.has_x1 else ''})")
    return model


def _load_vae(name: str, device: torch.device):
    key = f"vae:{name}"
    if key in _CACHE:
        return _CACHE[key]
    from diffusers import AutoencoderKL
    path = _find_file("vae", name)
    # FLUX.1 VAE config (auto-detection in from_single_file misfires on this layout)
    flux_cfg = dict(
        act_fn="silu", block_out_channels=[128, 256, 512, 512],
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
        force_upcast=True, in_channels=3, latent_channels=16,
        latents_mean=None, latents_std=None, layers_per_block=2,
        mid_block_add_attention=True, norm_num_groups=32, out_channels=3,
        sample_size=1024, scaling_factor=0.3611, shift_factor=0.1159,
        use_post_quant_conv=False, use_quant_conv=False,
    )
    vae = AutoencoderKL(**flux_cfg)
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    vae.load_state_dict(sd, strict=True)
    vae = vae.to(device=device).eval().requires_grad_(False)
    _CACHE[key] = vae
    print(f"[StarKandinskySR] VAE loaded: {name}")
    return vae


def _vae_files() -> List[str]:
    try:
        files = folder_paths.get_filename_list("vae")
    except Exception:
        files = []
    return files or ["ae.safetensors"]


# ---------------------------------------------------------------------------
# Inference (adapted from the MIT reference pipeline)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _infer_tile(model, vae, pixels: torch.Tensor, timestep: float, device: torch.device) -> torch.Tensor:
    """One tiled one-step correction. pixels: [B, 3, 1024, 1024] in 0..1."""
    x = pixels.to(device=device, dtype=torch.float32) * 2.0 - 1.0
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        encoded = vae.encode(x)
    dist = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
    lq = dist.mode().float() * VAE_SCALING                       # [B, 16, 128, 128]
    batch, _, height, width = lq.shape
    hidden = lq.permute(0, 2, 3, 1).unsqueeze(1)                  # [B, 1, H, W, C]

    patch_t, patch_h, patch_w = (1, 2, 2)
    rope_pos = (
        torch.arange(1 // patch_t, device=device),
        torch.arange(height // patch_h, device=device),
        torch.arange(width // patch_w, device=device),
    )
    model_t = torch.full((batch,), timestep * 1000.0, device=device, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        prediction = model(hidden.to(dtype=torch.bfloat16), model_t, rope_pos)
    if isinstance(prediction, tuple):
        prediction = prediction[0]
    prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()  # [B, 16, 128, 128]
    corrected = lq - timestep * prediction
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        decoded = vae.decode((corrected / VAE_SCALING).to(dtype=torch.bfloat16))
    if hasattr(decoded, "sample"):
        decoded = decoded.sample
    elif isinstance(decoded, tuple):
        decoded = decoded[0]
    return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5


@torch.no_grad()
def _sr_one_image(model, vae, image_chw: torch.Tensor, scale: int, timestep: float,
                  tile_batch_size: int, device: torch.device) -> torch.Tensor:
    """Super-resolve one (3, H, W) float image in 0..1. Returns (3, H*s, W*s)."""
    pixels = image_chw.unsqueeze(0).float().cpu().clamp(0.0, 1.0)
    lq_tile = TILE_SIZE // scale
    stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
    padded, orig_h, orig_w = _pad_to_min_tile(pixels, lq_tile)
    tops = _tile_positions(padded.shape[-2], lq_tile, stride)
    lefts = _tile_positions(padded.shape[-1], lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]

    out_h, out_w = padded.shape[-2] * scale, padded.shape[-1] * scale
    accumulator = torch.zeros(1, 3, out_h, out_w, device=device)
    weights = torch.zeros(1, 1, out_h, out_w, device=device)

    for start in range(0, len(cells), tile_batch_size):
        chunk = cells[start:start + tile_batch_size]
        tiles = []
        for row, col in chunk:
            top, left = tops[row], lefts[col]
            tile = padded[:, :, top:top + lq_tile, left:left + lq_tile]
            tiles.append(F.interpolate(tile, size=(TILE_SIZE, TILE_SIZE), mode="bicubic", align_corners=False))
        batch = torch.cat(tiles).clamp(0.0, 1.0).to(device)
        preds = _infer_tile(model, vae, batch, timestep, device)
        for index, (row, col) in enumerate(chunk):
            window = _boundary_window(
                TILE_SIZE, TILE_SIZE,
                top=row == 0, bottom=row == len(tops) - 1,
                left=col == 0, right=col == len(lefts) - 1,
                device=device,
            )[None, None]
            top_hr, left_hr = tops[row] * scale, lefts[col] * scale
            accumulator[:, :, top_hr:top_hr + TILE_SIZE, left_hr:left_hr + TILE_SIZE] += preds[index:index + 1] * window
            weights[:, :, top_hr:top_hr + TILE_SIZE, left_hr:left_hr + TILE_SIZE] += window
    out = accumulator / weights.clamp_min(1e-6)
    return out[0, :, :orig_h * scale, :orig_w * scale].cpu()


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class StarKandinskyImageSR:
    """Kandinsky ImageSR 2.0: tiled one-step image upscale x2/x4 or 1x refinement (batch = video frames)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "transformer": (_scan_transformers(), {"default": "kandinsky-sr/kandinsky_image_sr_2.0_bf16.safetensors", "tooltip": "ImageSR transformer in models/diffusion_models (subfolders scanned). bf16 = best quality, int8_convrot = less VRAM."}),
                "vae": (_vae_files(), {"default": "ae.safetensors", "tooltip": "Must be the FLUX.1 VAE (ae.safetensors) - the pipeline is built around its 8x compression and 0.3611 scaling. The Kandinsky KVAE is a 3D video VAE and does NOT work here."}),
                "scale": (["2x", "1x", "1x HQ", "4x"], {"tooltip": "2x/4x = upscale. 1x = direct refinement at native resolution, no resizing. 1x HQ = refinement via the trained 2x pipeline, then downsampled back (slower, smoother). Use 1x HQ for weights trained for 2x/4x only; use plain 1x for weights natively trained for 1x."}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8,
                                       "tooltip": "How much detail the model invents. 4 is the release default; 0 = most faithful, 8 = most creative."}),
                "tile_batch_size": ("INT", {"default": 1, "min": 1, "max": 8,
                                            "tooltip": "Tiles evaluated together - raise for speed if VRAM allows."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = "\u2b50StarNodes/Image And Latent"
    DESCRIPTION = "Kandinsky ImageSR 2.0 tiled one-step upscale (x2/x4) or 1x refinement pass at native resolution. Batched images/video frames are processed frame by frame."

    def upscale(self, image, transformer, vae, scale, creativity, tile_batch_size):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scale_str = str(scale).lower().strip()
        hq = scale_str == "1x hq"
        scale = 4 if scale_str.startswith("4") else (1 if scale_str.startswith("1") else 2)
        model = _load_transformer(transformer, device)
        vae_model = _load_vae(vae, device)
        # timestep ladder: native x1 values when the transformer has them (28 Nov 2026 packaging);
        # otherwise 1x uses the x2 ladder, which every packaging bakes. 1x HQ is a real x2 run
        # internally, so it always uses the x2 ladder.
        if scale == 1 and not hq and getattr(model, "has_x1", False):
            ladder = CREATIVITY_TIMESTEPS_X1
        elif scale == 1:
            ladder = CREATIVITY_TIMESTEPS[2]
        else:
            ladder = CREATIVITY_TIMESTEPS[scale]
        timestep = ladder[max(0, min(8, int(creativity)))]

        # ComfyUI IMAGE: [B, H, W, C] in 0..1 - each batch entry is one frame/image
        # the VAE is strictly 3-channel: drop alpha, broadcast grayscale
        if image.shape[-1] == 4:
            image = image[..., :3]
        elif image.shape[-1] == 1:
            image = image.repeat(1, 1, 1, 3)
        frames = image.permute(0, 3, 1, 2)
        results = []
        n = frames.shape[0]
        for i in range(n):
            print(f"[StarKandinskySR] frame {i + 1}/{n}, scale {scale_str}, timestep {timestep}", flush=True)
            if scale == 1 and hq:
                # HQ refinement: run the trained 2x pipeline and downsample back -
                # hallucinated noise averages out, detail stays
                orig_h, orig_w = frames[i].shape[-2], frames[i].shape[-1]
                up = _sr_one_image(model, vae_model, frames[i], 2, timestep,
                                   int(tile_batch_size), device)
                refined = F.interpolate(up.unsqueeze(0), size=(orig_h, orig_w),
                                        mode="bicubic", align_corners=False, antialias=True)[0]
                results.append(refined)
            else:
                results.append(_sr_one_image(model, vae_model, frames[i], scale, timestep,
                                             int(tile_batch_size), device))
        out = torch.stack(results).permute(0, 2, 3, 1).clamp(0.0, 1.0)
        return (out,)


NODE_CLASS_MAPPINGS = {"StarKandinskyImageSR": StarKandinskyImageSR}
NODE_DISPLAY_NAME_MAPPINGS = {"StarKandinskyImageSR": "\u2b50 Star Kandinsky Image SR"}

# ---------------------------------------------------------------------------
# Attribution: the tiling helpers, baked-transformer structure, pipeline logic and
# creativity/timestep tables in this file are adapted from kandinskylab's
# kandinsky-image-sr (https://github.com/kandinskylab/kandinsky-image-sr):
#
# MIT License - Copyright (c) 2026 kandinskylab
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# ---------------------------------------------------------------------------
