"""Star Minimax Pi-Flow Option

Runs the LakonLab pi-H3 DWD adapters (2-step / 4-step, e.g.
pi_h3_2step_dwd_adapter_int8_convrot.safetensors in models/loras) on
⭐ Star Minimax All In One - fully in-process, no external node pack.

The option bundle tells the AIO to:
  1. patch the adapter onto the diffusion model (Diffusers-keyed "set"
     tensors + LoRA pairs, ComfyUI-quantized weights dequantized),
  2. apply the MiniMax H3 sigma shift (12 video / 3 audio by default),
  3. sample with the pi-Flow sigma schedule (raw-t grid mapped through the
     model's own shift) using euler,
  4. decode the video WITHOUT the video VAE: the adapter's DWD pixel head
     decodes the denoiser's final hidden states at the last sampling step.

Audio still decodes through the audio VAE, and every other AIO feature
(prompt, references, model override, outputs) works as before.

Adapter application and DWD head are self-contained ports of the
Apache-2.0 licensed ComfyUI-piFlow pack by Hansheng Chen / Lakonik
(https://github.com/Lakonik/ComfyUI-piFlow) - only the MiniMax H3 parts,
using ComfyUI core modules (Sol-H3 ViT decoder) as the base.
"""

import logging

import torch
from torch import nn

import comfy.ldm.modules.attention
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.model_sampling
import comfy.ops
import comfy.patcher_extension
import comfy.sd
import comfy.utils
import folder_paths
from comfy.ldm.minimax.vae import NonCausalViT3DDecoder

DWD_PIXELS_KEY = "star_piflow_dwd_pixels"
PIXEL_PATCH_SIZE = (32, 32)   # 1x2x2 latents of the 16x VAE per H3 video token


# ---------------------------------------------------------------------------
# pi-Flow sigma schedule (piflow_scheduler.get_piflow_schedule)
# ---------------------------------------------------------------------------
def piflow_sigmas(model_sampling, steps, min_raw_t, max_raw_t, final_step_size_scale):
    raw_t = torch.linspace(
        max_raw_t,
        (max_raw_t - min_raw_t) * final_step_size_scale
        / (steps - 1 + final_step_size_scale) + min_raw_t, steps)
    sigmas = torch.tensor(
        [model_sampling.percent_to_sigma(1.0 - t) for t in raw_t.tolist()])
    return torch.cat([sigmas, sigmas.new_zeros(1)])


# ---------------------------------------------------------------------------
# MiniMax H3 sigma shift (MiniMaxH3SigmaShift)
# ---------------------------------------------------------------------------
def apply_h3_shift(model, shift_video, shift_audio):
    m = model.clone()

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV,
                                comfy.model_sampling.CONST):
        pass

    original = m.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(model.model.model_config)
    model_sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    m.add_object_patch("model_sampling", model_sampling)
    to = m.model_options["transformer_options"] = \
        m.model_options.get("transformer_options", {}).copy()
    to["minimax_h3_sigma_shift_video"] = shift_video
    to["minimax_h3_sigma_shift_audio"] = shift_audio
    return m


# ---------------------------------------------------------------------------
# Adapter key mapping (lakonlab_loaders.minimax_h3_to_diffusers)
# ---------------------------------------------------------------------------
def minimax_h3_adapter_keys(dit_config, output_prefix=""):
    inner_dim = dit_config["num_attention_heads"] * dit_config["attention_head_dim"]
    key_map = {}

    def add_block_keys(prefix_from, prefix_to, block_map):
        qkv = f"{prefix_to}.attn.qkv_proj.weight"
        key_map[f"{prefix_from}.attn.to_q.weight"] = (qkv, (0, 0, inner_dim))
        key_map[f"{prefix_from}.attn.to_k.weight"] = (qkv, (0, inner_dim, inner_dim))
        key_map[f"{prefix_from}.attn.to_v.weight"] = (qkv, (0, inner_dim * 2, inner_dim))
        # mlp.fc1 stores the two swiglu halves of ff.net.0.proj swapped
        key_map[f"{prefix_from}.ff.net.0.proj.weight"] = (
            f"{prefix_to}.mlp.fc1.weight", None, comfy.utils.swap_scale_shift)
        for k_from, k_to in block_map.items():
            key_map[f"{prefix_from}.{k_from}"] = f"{prefix_to}.{k_to}"

    refiner_block_map = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.norm_q.weight": "attn.q_norm.weight",
        "attn.norm_k.weight": "attn.k_norm.weight",
        "attn.to_out.0.weight": "attn.out_proj.weight",
        "ff.net.2.weight": "mlp.fc2.weight",
    }
    block_map = {
        **refiner_block_map,
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
        "adaln_proj.folded_bias": "adaln_proj.linear.bias",
    }
    for index in range(dit_config.get("token_refiner_num_layers", 0)):
        add_block_keys(f"token_refiner.refiner_blocks.{index}",
                       f"{output_prefix}token_refiner.blocks.{index}", refiner_block_map)
    for index in range(dit_config.get("num_layers", 0)):
        add_block_keys(f"transformer_blocks.{index}",
                       f"{output_prefix}blocks.{index}", block_map)

    for comfy_k, diffusers_k in {
        "video_patch_proj.weight": "proj_in.weight",
        "video_patch_proj.bias": "proj_in.bias",
        "audio_patch_proj.weight": "audio_proj_in.weight",
        "audio_patch_proj.bias": "audio_proj_in.bias",
        "condition_proj.weight": "context_embedder.weight",
        "condition_proj.bias": "context_embedder.bias",
        "adaln_t_table": "time_embedder.table",
        "token_refiner.final_norm.weight": "token_refiner.final_norm.weight",
        "final_layer.norm.weight": "norm_out.norm.weight",
        "final_layer.adaln_proj.linear.weight": "norm_out.linear.weight",
        "final_layer.adaln_proj.linear.bias": "norm_out.linear.bias",
        "final_layer.adaln_proj.linear.bias": "norm_out.folded_bias",
        "final_layer.video_out.weight": "proj_out.weight",
        "final_layer.video_out.bias": "proj_out.bias",
        "final_layer.audio_out.weight": "audio_proj_out.weight",
        "final_layer.audio_out.bias": "audio_proj_out.bias",
    }.items():
        key_map[diffusers_k] = f"{output_prefix}{comfy_k}"
    return key_map


# ---------------------------------------------------------------------------
# Adapter application (loader_utils: split/convert/patch, MiniMax H3 only)
# ---------------------------------------------------------------------------
_LORA_REQUIRED_PAIRS = (
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A", ".lora_B"),
)
_LORA_PRIMARY_SUFFIXES = tuple(s for pair in _LORA_REQUIRED_PAIRS for s in pair)
_LORA_COMPANION_SUFFIXES = _LORA_PRIMARY_SUFFIXES + (
    ".alpha", ".dora_scale", ".lora_A.bias", ".lora_B.bias",
    ".lora_mid.weight", ".reshape_weight",
)
_QUANTIZATION_POSTFIXES = (
    "scale_input", "scale_weight", "input_scale", "weight_scale",
    "weight_scale_2", "comfy_quant",
)


def _key_without_suffix(key, suffixes):
    for suffix in suffixes:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


def _quantization_layer_from_key(key):
    for postfix in _QUANTIZATION_POSTFIXES:
        suffix = "." + postfix
        if key.endswith(suffix):
            return key[: -len(suffix)], postfix
    return None, None


def _mapped_weight_key(key_mapping, weight_key):
    mapped = key_mapping.get(weight_key)
    if mapped is None:
        return weight_key
    return mapped if isinstance(mapped, str) else mapped[0]


def split_adapter_state_dict(adapter_sd):
    """Complete LoRA groups vs. tensors merged into the base model."""
    lora_roots = set()
    for key in adapter_sd:
        root = _key_without_suffix(key, _LORA_PRIMARY_SUFFIXES)
        if root is not None:
            lora_roots.add(root)
    for root in lora_roots:
        matching_pairs = [pair for pair in _LORA_REQUIRED_PAIRS
                          if root + pair[0] in adapter_sd or root + pair[1] in adapter_sd]
        if not any(root + left in adapter_sd and root + right in adapter_sd
                   for left, right in matching_pairs):
            raise ValueError(f"Incomplete LoRA pair for adapter layer: {root}")
    lora_sd, full_sd = {}, {}
    for key, value in adapter_sd.items():
        root = _key_without_suffix(key, _LORA_COMPANION_SUFFIXES)
        (lora_sd if root in lora_roots else full_sd)[key] = value
    return full_sd, lora_sd


def convert_diffusers_to_comfyui(state_dict, diffusers_weight, comfy_weight_map,
                                 cloned_weight_keys=None):
    """From convert_diffusers_mmdit: updates state_dict in place."""
    if cloned_weight_keys is None:
        cloned_weight_keys = set()
    if isinstance(comfy_weight_map, str):
        state_dict[comfy_weight_map] = diffusers_weight
        return comfy_weight_map
    comfy_weight_key = comfy_weight_map[0]
    convert = comfy_weight_map[2] if len(comfy_weight_map) > 2 else (lambda a: a)
    offset = comfy_weight_map[1]
    converted_weight = convert(diffusers_weight)
    if offset is not None:
        updated_weight = state_dict.get(comfy_weight_key, None)
        if updated_weight is None:
            updated_shape = list(diffusers_weight.shape)
            updated_shape[offset[0]] = offset[1] + offset[2]
            updated_weight = torch.empty(updated_shape, device=diffusers_weight.device,
                                         dtype=diffusers_weight.dtype)
        elif comfy_weight_key not in cloned_weight_keys:
            updated_weight = updated_weight.clone()
            cloned_weight_keys.add(comfy_weight_key)
        if updated_weight.shape[offset[0]] < offset[1] + offset[2]:
            expanded_shape = list(diffusers_weight.shape)
            expanded_shape[offset[0]] = offset[1] + offset[2]
            expanded_weight = torch.empty(expanded_shape, device=diffusers_weight.device,
                                          dtype=diffusers_weight.dtype)
            expanded_weight.narrow(offset[0], 0, updated_weight.shape[offset[0]])[:] = updated_weight
            updated_weight = expanded_weight
            cloned_weight_keys.add(comfy_weight_key)
        updated_weight.narrow(offset[0], offset[1], offset[2])[:] = converted_weight
    else:
        updated_weight = converted_weight
    state_dict[comfy_weight_key] = updated_weight
    return comfy_weight_key


def load_adapter_module(module, sd):
    """Load adapter tensors as stored; mixed-precision Linears keep the
    adapter's dtype instead of the compute dtype."""
    for name, m in module.named_modules():
        prefix = name + "." if name else ""
        if hasattr(m, "factory_kwargs") and prefix + "weight" in sd \
                and prefix + "comfy_quant" not in sd:
            dtype = sd[prefix + "weight"].dtype
            m.factory_kwargs = dict(m.factory_kwargs, dtype=dtype)
            if m.bias is not None:
                m.bias = torch.nn.Parameter(torch.empty_like(m.bias, dtype=dtype),
                                            requires_grad=False)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    if len(missing) > 0 or len(unexpected) > 0:
        raise ValueError(f"Adapter tensors do not match the module: "
                         f"missing {missing}, unexpected {unexpected}")


def patch_model_with_adapter(model, adapter_sd, key_mapping, adapter_strength=1.0):
    """Non-LoRA tensors become "set" weight patches (quantized adapter
    weights dequantized); LoRA tensors go through ComfyUI's LoRA patching."""
    full_sd, lora_sd = split_adapter_state_dict(adapter_sd)
    diffusion_model = model.model.diffusion_model
    sd = {}
    for key, value in full_sd.items():
        if key in key_mapping:
            convert_diffusers_to_comfyui(sd, value, key_mapping[key])
        else:
            layer, postfix = _quantization_layer_from_key(key)
            if postfix is not None:
                key = _mapped_weight_key(key_mapping, layer + ".weight")[: -len("weight")] + postfix
            sd[key] = value

    model_sd = diffusion_model.state_dict()

    def in_model(key):
        layer, postfix = _quantization_layer_from_key(key)
        return (key if postfix is None else layer + ".weight") in model_sd

    ignored = [k for k in sd if not in_model(k)]
    if ignored:
        logging.warning("[Star Pi-Flow] adapter tensors not in the model, ignored: %s", ignored)
    sd = {k: v for k, v in sd.items() if in_model(k)}

    for layer in {k[: -len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant")}:
        old = comfy.utils.get_attr(diffusion_model, layer)
        linear = comfy.ops.mixed_precision_ops().Linear(
            old.in_features, old.out_features, bias=False, device="cpu")
        load_adapter_module(linear, {k[len(layer) + 1:]: sd.pop(k) for k in list(sd)
                                     if k.rpartition(".")[0] == layer
                                     and k.rpartition(".")[2] != "bias"})
        sd[layer + ".weight"] = linear.weight.dequantize()
    for key, value in sd.items():
        if value.shape != model_sd[key].shape:
            raise ValueError(f"Adapter tensor {key} has shape {tuple(value.shape)}, "
                             f"expected {tuple(model_sd[key].shape)}.")

    model = model.clone()
    for key in sd:
        model.patches.pop("diffusion_model." + key, None)
    model.add_patches({"diffusion_model." + key: ("set", (value,)) for key, value in sd.items()}, 1.0)
    if lora_sd:
        # stock model_lora_keys_unet cannot map Diffusers-keyed LoRA onto
        # MiniMax H3 - the piFlow pack monkey-patches it globally; do the
        # same mapping, but scoped to this one load.
        old_keys_fn = comfy.lora.model_lora_keys_unet

        def minimax_lora_keys(m, key_map={}):
            key_map = old_keys_fn(m, key_map)
            for k, to in minimax_h3_adapter_keys(
                    m.model_config.unet_config, output_prefix="diffusion_model.").items():
                if k.endswith(".weight"):
                    base = k[: -len(".weight")]
                    key_map["diffusion_model." + base] = to
                    key_map["transformer." + base] = to
                    key_map["lycoris_" + base.replace(".", "_")] = to
                    key_map[base] = to
            return key_map

        comfy.lora.model_lora_keys_unet = minimax_lora_keys
        try:
            model, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, adapter_strength, 0)
        finally:
            comfy.lora.model_lora_keys_unet = old_keys_fn
    return model


# ---------------------------------------------------------------------------
# DWD pixel head (architectures/dwd_head.py + sol_h3.py + minimax_h3_dwd.py)
# ---------------------------------------------------------------------------
PATCH, PATCH_T, OUT_CH = 16, 4, 3
FRAMES_TO_TRIM = 3
COLOR_MEAN = (-0.03, -0.088, -0.188)   # Sol ImageNet-normalized RGB -> [-1, 1]
COLOR_STD = (0.458, 0.448, 0.45)


class DWDPixelsHolder:
    """Decoded pixels of one sampling run (not a dict: ComfyUI copies those
    with the model options)."""
    def __init__(self):
        self.pixels = None


class SolH3DWDHead(NonCausalViT3DDecoder):
    """DWD pixel refiner from the last Sol-H3-VAE decoder layers: a full-rank
    linear expansion maps every denoiser token onto 16-pixel Sol tokens, then
    the native non-causal decoder stack refines them into pixels."""

    def __init__(self, in_channels, pixel_patch_size, num_layers, dtype=None,
                 device=None, operations=None):
        super().__init__(num_layers=num_layers, operations=operations)
        del self.x_embedder   # tokens come from feature_expand
        self.expansion = (pixel_patch_size[0] // PATCH, pixel_patch_size[1] // PATCH)
        self.feature_expand = operations.Linear(
            in_channels, self.dim * self.expansion[0] * self.expansion[1],
            dtype=dtype, device=device)
        self.first_frame_proj_out = operations.Linear(
            self.dim, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH,
            dtype=dtype, device=device)

    @classmethod
    def from_state_dict(cls, sd, in_channels, pixel_patch_size, dtype=None,
                        device=None, operations=None):
        num_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
        return cls(in_channels, pixel_patch_size, num_layers,
                   dtype=dtype, device=device, operations=operations)

    def expand(self, features, token_grid_size):
        t, h, w = token_grid_size
        e_h, e_w = self.expansion
        T, H, W = t, h * e_h, w * e_w
        D, S = self.dim, self.num_global
        geo = self._build_geometry(T, H, W)
        rows = geo["rows"]
        x = torch.empty(rows[-1][1], D, dtype=features.dtype, device=features.device)
        frames = features[0].view(t, h * w, -1)
        for b, (r0, r1) in enumerate(rows):
            f = frames[b * self.block:(b + 1) * self.block]
            x[r0:r1 - S] = self.feature_expand(f).view(
                -1, h, w, e_h, e_w, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, D)
        x[geo["glob"].to(x.device)] = torch.cat(
            [comfy.ops.cast_to_input(self.register_tokens[0], x), x.new_zeros(1, D)], 0
        ).repeat(len(rows), 1)
        return x, geo, (T, H, W)

    def refine(self, x, geo, latent_shape):
        T, H, W = latent_shape
        heads, dh, D, S, R = self.heads, self.dim_head, self.dim, self.num_global, self.ring
        dev = x.device
        rows, slot_rows = geo["rows"], geo["slot_rows"]
        gslot = geo["gslot"].to(dev)
        shifts = [(sh["ids"].to(dev),
                   [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]],
                   sh["blocks_at"]) for sh in geo["shifts"]]
        q, k, v = (torch.empty(R * slot_rows, heads, dh, dtype=x.dtype, device=dev)
                   for _ in range(3))
        attn_out = torch.empty(R * slot_rows, D, dtype=x.dtype, device=dev)
        for li, blk in enumerate(self.blocks):
            attn, (ids, windows_at, blocks_at) = blk.attn, shifts[li % 2]
            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + r1 - r0
                qkv = comfy.ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=blk.norm1)
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, self.pos_embed(ids[None, r0:r1].to(x.dtype)))
                q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
                for qi, ki in windows_at[b]:
                    attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
                gs = gslot[b]
                attn_out[gs] = comfy.ldm.modules.attention.optimized_attention(
                    *(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1])),
                    heads, skip_reshape=True)[0]
                for c in blocks_at[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    x[c0:c1] = blk.post_attention(attn_out[cs:cs + c1 - c0], x[c0:c1])
        del q, k, v, attn_out, shifts

        first_t = PATCH_T - FRAMES_TO_TRIM
        num_frames = sum(first_t + ((r1 - r0 - S) // (H * W) - 1) * PATCH_T for r0, r1 in rows)
        pixels = torch.empty(num_frames, OUT_CH, H * PATCH, W * PATCH,
                             device=comfy.model_management.intermediate_device())
        f0 = 0
        for r0, r1 in rows:
            n = (r1 - r0 - S) // (H * W)
            y = self.norm_out(x[r0:r1 - S]).view(n, H, W, D)
            out = [self.first_frame_proj_out(y[:1]).view(H, W, OUT_CH, first_t, PATCH, PATCH).permute(
                3, 2, 0, 4, 1, 5).reshape(first_t, OUT_CH, H * PATCH, W * PATCH)]
            if n > 1:
                out.append(self.proj_out(y[1:]).view(n - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH).permute(
                    0, 4, 3, 1, 5, 2, 6).reshape((n - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH))
            out = torch.cat(out)
            pixels[f0:f0 + out.shape[0]].copy_(out)
            f0 += out.shape[0]
        mean = torch.tensor(COLOR_MEAN, device=pixels.device).view(-1, 1, 1)
        std = torch.tensor(COLOR_STD, device=pixels.device).view(-1, 1, 1)
        return pixels.mul_(std).add_(mean).clamp_(-1, 1)[None]

    def forward_dwd_head(self, features, token_grid_size):
        expanded = self.expand(features, token_grid_size)
        del features
        return self.refine(*expanded)


class MiniMaxH3DWDNormOut(nn.Module):
    """Affine-free LayerNorm modulated by (scale, shift) = linear(silu(t_emb))."""
    def __init__(self, hidden, t_dim, eps, dtype=None, device=None, operations=None):
        super().__init__()
        self.eps = eps
        self.linear = operations.Linear(t_dim, 2 * hidden, dtype=dtype, device=device)

    def forward(self, x, t_emb, row):
        t_emb = nn.functional.silu(t_emb).to(self.linear.weight.dtype)
        scale, shift = self.linear(t_emb).to(x.dtype).chunk(2, dim=-1)
        return nn.functional.layer_norm(x, x.shape[-1:], eps=self.eps).mul_(1 + scale[row]).add_(shift[row])


class MiniMaxH3DWD(nn.Module):
    """The DWD output norm + Sol pixel head: at the last sampling step the
    final hidden states of the target video rows decode directly to pixels."""

    def __init__(self, dwd_sd, eps, dtype=None, device=None, operations=None):
        super().__init__()
        hidden, t_dim = dwd_sd["dwd_norm_out.linear.weight"].shape
        hidden //= 2
        refiner_sd = {k[len("dwd_pixel_refiner."):]: v for k, v in dwd_sd.items()
                      if k.startswith("dwd_pixel_refiner.")}
        if "register_tokens" not in refiner_sd:
            raise ValueError("Unknown DWD pixel refiner (expected the Sol-H3 "
                             "register_tokens refiner in the adapter)")
        self.dwd_pixel_refiner = SolH3DWDHead.from_state_dict(
            refiner_sd, hidden, PIXEL_PATCH_SIZE, dtype=dtype, device=device, operations=operations)
        self.dwd_norm_out = MiniMaxH3DWDNormOut(hidden, t_dim, eps,
                                                dtype=dtype, device=device, operations=operations)

    def decode(self, h, t_emb, mod_segments, layout):
        _, latent_t, latent_h, latent_w, _ = layout.signature
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        row = next(r for a, b, r in mod_segments if (a, b) == (va, vb)) // 3
        # bf16, like the head: H3's pre-norm hidden states can be huge and
        # would overflow fp16 (the DWD LayerNorm rescales them afterwards)
        h = h.to(torch.bfloat16)
        pixels = self.dwd_pixel_refiner.forward_dwd_head(
            self.dwd_norm_out(h[va:vb], t_emb, row)[None],
            (latent_t, latent_h // 2, latent_w // 2))[0]
        return pixels.add_(1).mul_(0.5).permute(0, 2, 3, 1).half()


def _dequantize_dwd_sd(dwd_sd):
    """Replace ComfyUI-quantized DWD weights with plain fp16 tensors, so the
    head can run on stock torch modules - no manual-cast ops anywhere."""
    out = dict(dwd_sd)
    for layer in {k[: -len(".comfy_quant")] for k in dwd_sd if k.endswith(".comfy_quant")}:
        layer_sd = {k[len(layer) + 1:]: out.pop(k) for k in list(out)
                    if k.rpartition(".")[0] == layer and k.rpartition(".")[2] != "bias"}
        weight_shape = layer_sd["weight"].shape
        linear = comfy.ops.mixed_precision_ops().Linear(
            weight_shape[1], weight_shape[0], bias=False, device="cpu")
        load_adapter_module(linear, layer_sd)
        out[layer + ".weight"] = linear.weight.dequantize().to(torch.bfloat16)
    return out


def install_dwd(model, dwd_sd):
    """Install the DWD head as its own ModelPatcher (loaded/offloaded with the
    denoiser), wrap _run_blocks to decode the final hidden states at the last
    sigma of the positive pass, and return (model, holder) - the AIO reads the
    pixels from the holder after sampling instead of running the video VAE.

    The head runs entirely in bf16 on plain torch modules. bf16 is essential:
    H3's final hidden states can reach huge magnitudes before the DWD norm
    (its LayerNorm rescales them), which would overflow fp16 to inf/NaN."""
    dwd_sd = _dequantize_dwd_sd(dwd_sd)
    dwd = MiniMaxH3DWD(
        dwd_sd, model.model.diffusion_model.final_layer.norm.eps,
        dtype=torch.bfloat16, device=model.offload_device,
        operations=comfy.ops.disable_weight_init)
    load_adapter_module(dwd, dwd_sd)
    dwd = dwd.to(torch.bfloat16)
    dwd.manual_cast_dtype = torch.bfloat16   # pin any patcher-level casts too
    head = comfy.model_patcher.ModelPatcher(
        dwd, load_device=model.load_device, offload_device=model.offload_device)
    holder = DWDPixelsHolder()

    model = model.clone()
    model.set_additional_models("star_piflow_dwd", [head])
    run_blocks = model.get_model_object("diffusion_model._run_blocks")

    def run_blocks_and_decode(h, t_emb, mod_segments, layout, transformer_options):
        h = run_blocks(h, t_emb, mod_segments, layout, transformer_options)
        sigmas = transformer_options.get("sigmas")
        sample_sigmas = transformer_options.get("sample_sigmas")
        if transformer_options.get(DWD_PIXELS_KEY) is not None \
                and transformer_options.get("cond_or_uncond") == [0] and torch.isclose(
                    sigmas.flatten()[0].float(),
                    sample_sigmas[sample_sigmas > 0][-1].float().to(sigmas.device)):
            holder.pixels = dwd.decode(h, t_emb, mod_segments, layout)
            logging.info("[Star Pi-Flow] DWD decode: h %s %s [%.3f..%.3f] | "
                         "segments %s | pixels %s [%.3f..%.3f] mean %.3f",
                         tuple(h.shape), h.dtype, h.min().item(), h.max().item(),
                         [(s[0], s[1], s[2]) for s in layout.segments],
                         tuple(holder.pixels.shape), holder.pixels.min().item(),
                         holder.pixels.max().item(), holder.pixels.mean().item())
        return h

    def outer_sample_wrapper(executor, noise, latent_image, sampler, sigmas, *args,
                             latent_shapes=None, **kwargs):
        executor.class_obj.model_options.setdefault("transformer_options", {})[DWD_PIXELS_KEY] = holder
        return executor(noise, latent_image, sampler, sigmas, *args,
                        latent_shapes=latent_shapes, **kwargs)

    model.add_object_patch("diffusion_model._run_blocks", run_blocks_and_decode)
    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                               "star_piflow_dwd", outer_sample_wrapper)
    return model, holder


# ---------------------------------------------------------------------------
# One-call orchestration for the AIO
# ---------------------------------------------------------------------------
def apply_piflow(model, settings):
    """Adapter patch + sigma shift + DWD head. Returns (model, dwd_holder);
    holder is None when the adapter carries no DWD head (VAE decode fallback)."""
    image_model = model.model.model_config.unet_config.get("image_model")
    if image_model not in ("minimax_h3", "minimax_h3_image"):
        raise ValueError(f"[Star Pi-Flow] adapters need a MiniMax H3 model, got: {image_model}")
    adapter_path = folder_paths.get_full_path_or_raise("loras", settings["adapter_name"])
    adapter_sd = comfy.utils.load_torch_file(adapter_path)
    dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}
    model = patch_model_with_adapter(
        model, adapter_sd,
        minimax_h3_adapter_keys(model.model.model_config.unet_config),
        settings["adapter_strength"])
    model = apply_h3_shift(model, settings["sigma_shift_video"], settings["sigma_shift_audio"])
    if settings.get("sparse_attention", True):
        # the reference pi-H3 workflow runs the DiT with sol-attn + exact
        # text/audio/reference sinks - full attention on ~100k packed rows
        # destabilizes the final hidden states the DWD head decodes
        from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention
        model = apply_block_sparse_attention(
            model, tau=1.0, topk_ratio=0.0, vsa=False,
            start_percent=0.0, end_percent=1.0, min_tokens=12288,
            dense_blocks=[0, 1], sink_conditioning="exact_kv_and_rows",
            extra_tokens=256, verbose=False)
    holder = None
    if dwd_sd:
        model, holder = install_dwd(model, dwd_sd)
    else:
        logging.warning("[Star Pi-Flow] adapter has no dwd_ tensors - video "
                        "decodes with the video VAE as usual")
    logging.info("[Star Pi-Flow] adapter '%s' @ %.2f | shift %.1f/%.1f | DWD head %s",
                 settings["adapter_name"], settings["adapter_strength"],
                 settings["sigma_shift_video"], settings["sigma_shift_audio"],
                 "installed" if holder is not None else "missing")
    return model, holder


# ---------------------------------------------------------------------------
# The option node
# ---------------------------------------------------------------------------
from comfy_api.latest import io


class StarMinimaxPiFlowOption(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        loras = folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="StarMinimaxPiFlowOption",
            display_name="⭐ Star Minimax Pi-Flow Option",
            category="⭐StarNodes/Video",
            description=(
                "pi-H3 DWD fast sampling for ⭐ Star Minimax All In One, without "
                "the ComfyUI-piFlow pack: loads the 2-step/4-step DWD adapter from "
                "models/loras, applies the pi-Flow sigma schedule with euler and "
                "decodes the video with the adapter's DWD pixel head - no video "
                "VAE decode. Prompt, references, model override and all other AIO "
                "options keep working."),
            inputs=[
                io.Combo.Input("adapter_name", options=loras,
                               default=loras[0] if loras else "",
                               tooltip="The pi-H3 DWD adapter from models/loras "
                                       "(pi_h3_2step_dwd_adapter_*.safetensors for "
                                       "2 steps, pi_h3_4step_dwd_adapter_* for 4+)."),
                io.Float.Input("adapter_strength", default=1.0, min=-10.0, max=10.0,
                               step=0.05, tooltip="Adapter strength (1.0 = full)."),
                io.Int.Input("steps", default=4, min=2, max=16,
                             tooltip="Sampling steps of the pi-Flow schedule - 2 "
                                     "with the 2-step adapter, 4 with the 4-step one."),
                io.Boolean.Input("auto_max_raw_t", default=True,
                                 label_on="auto max_raw_t", label_off="manual",
                                 tooltip="Use the reference schedule's max_raw_t: "
                                         "0.93 for 2 steps, 0.96 for 4+ steps. Off = "
                                         "the max_raw_t widget below."),
                io.Float.Input("max_raw_t", default=0.93, min=0.0, max=1.0, step=0.01,
                               tooltip="Raw-t schedule start when auto is off."),
                io.Float.Input("min_raw_t", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Raw-t schedule floor (0.0 in the reference)."),
                io.Float.Input("final_step_size_scale", default=0.6, min=0.01, max=10.0,
                               step=0.01, tooltip="Last-step size scale (0.6 in the "
                                                  "reference pi-H3 workflow)."),
                io.Float.Input("sigma_shift_video", default=12.0, min=0.01, max=100.0,
                               step=0.01, tooltip="MiniMaxH3SigmaShift video value."),
                io.Float.Input("sigma_shift_audio", default=3.0, min=0.01, max=100.0,
                               step=0.01, tooltip="MiniMaxH3SigmaShift audio value."),
                io.Boolean.Input("decode_with_vae", default=False,
                                 label_on="VAE decode", label_off="DWD decode",
                                 tooltip="On: decode the video with the normal "
                                         "video VAE instead of the DWD pixel head "
                                         "(fallback while keeping pi-Flow sampling)."),
                io.Boolean.Input("sparse_attention", default=True,
                                 label_on="sol-attn", label_off="dense",
                                 tooltip="Apply the reference workflow's block-sparse "
                                         "attention (sol-attn, exact text/audio/reference "
                                         "sinks, dense blocks 0+1). Keep on - the DWD "
                                         "adapter expects these hidden-state statistics."),
            ],
            outputs=[
                io.Custom("STAR_MINIMAX_PIFLOW").Output(
                    "piflow_settings",
                    tooltip="Pi-Flow bundle for the 'piflow_settings' input of "
                            "⭐ Star Minimax All In One."),
            ],
        )

    @classmethod
    def execute(cls, adapter_name, adapter_strength, steps, auto_max_raw_t,
                max_raw_t, min_raw_t, final_step_size_scale,
                sigma_shift_video, sigma_shift_audio, decode_with_vae=False,
                sparse_attention=True) -> io.NodeOutput:
        if auto_max_raw_t:
            max_raw_t = 0.96 if steps > 2 else 0.93
        logging.info("[Star Pi-Flow Option] %s @ %.2f | %d steps | raw_t %.2f..%.2f | last-step x%.2f",
                     adapter_name, adapter_strength, steps, max_raw_t, min_raw_t,
                     final_step_size_scale)
        return io.NodeOutput({
            "adapter_name": adapter_name,
            "adapter_strength": float(adapter_strength),
            "steps": int(steps),
            "max_raw_t": float(max_raw_t),
            "min_raw_t": float(min_raw_t),
            "final_step_size_scale": float(final_step_size_scale),
            "sigma_shift_video": float(sigma_shift_video),
            "sigma_shift_audio": float(sigma_shift_audio),
            "decode_with_vae": bool(decode_with_vae),
            "sparse_attention": bool(sparse_attention),
        })


NODE_CLASS_MAPPINGS = {
    "StarMinimaxPiFlowOption": StarMinimaxPiFlowOption,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarMinimaxPiFlowOption": "⭐ Star Minimax Pi-Flow Option",
}
