"""Star BEN3 Background Remover - image matting with PramaLLC's BEN3.

BEN3 (Background Erase Network) is a multi-hypothesis segmentation model:
a DINOv3 ViT-B/16 encoder with a DPT segmentation head that produces three
mask hypotheses per image plus quality scores - the best hypothesis is picked
per image. The network architecture below is vendored from the official
release (https://github.com/PramaLLC/BEN3, https://huggingface.co/PramaLLC/BEN3),
MIT License, Copyright (c) 2026 Prama LLC - see the attribution notice at the
bottom of this file.

Weights: the official ben3.pth (pickle) converted to ben3.safetensors for
safety. Drop it into ComfyUI/models/ben3/ - everything is self-contained in
the checkpoint (encoder included), no hub downloads at runtime.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import folder_paths
import comfy.model_management

from comfy_api.latest import io

try:
    from safetensors.torch import load_file as _load_safetensors
except ImportError:  # pragma: no cover - safetensors ships with ComfyUI
    _load_safetensors = None

BEN3_MODEL_DIR = "ben3"
BEN3_IMAGE_SIZE = 1024

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


BEN3_DEFAULT_FILE = "ben3.safetensors"
BEN3_DOWNLOAD_URL = "https://huggingface.co/PramaLLC/BEN3/resolve/main/ben3.pth"


def _ben3_model_files() -> List[str]:
    """List BEN3 checkpoints in models/ben3 (recursive, forward-slash rel paths).
    The canonical ben3.safetensors is always offered - if missing, it is
    downloaded and converted automatically on first use."""
    base = os.path.join(folder_paths.models_dir, BEN3_MODEL_DIR)
    found: List[str] = []
    if os.path.isdir(base):
        for root, _dirs, files in os.walk(base):
            for f in sorted(files):
                if f.lower().endswith((".safetensors", ".pth", ".bin")):
                    rel = os.path.relpath(os.path.join(root, f), base).replace("\\", "/")
                    found.append(rel)
    if BEN3_DEFAULT_FILE not in found:
        found.append(BEN3_DEFAULT_FILE)
    return sorted(set(found))


def _download_and_convert_ben3(target_path: str) -> None:
    """Download the official ben3.pth (~443MB) from Hugging Face, convert it to
    safetensors and save it at target_path. Streams to a temp file; cleans up on
    failure."""
    import requests

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    tmp_path = target_path + ".download"
    print(f"[Star BEN3] model not found - downloading the official weights from {BEN3_DOWNLOAD_URL}")
    try:
        with requests.get(BEN3_DOWNLOAD_URL, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            done = 0
            next_report = 0.1
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done / total >= next_report:
                        print(f"[Star BEN3] downloading: {done / total * 100:.0f}% ({done // 2**20}/{total // 2**20} MB)")
                        next_report += 0.1

        print("[Star BEN3] download complete - converting to safetensors")
        state_dict = torch.load(tmp_path, map_location="cpu", weights_only=True)
        if _load_safetensors is None:
            raise RuntimeError("safetensors is not installed in this environment.")
        from safetensors.torch import save_file
        save_file(
            {k: v.contiguous() for k, v in state_dict.items()},
            target_path,
            metadata={"format": "pt", "architecture": "BEN3 DINOv3 ViT-B/16 + DPT",
                      "source": "PramaLLC/BEN3 (MIT)"},
        )
        del state_dict
        print(f"[Star BEN3] saved {target_path}")
    except Exception:
        for stale in (tmp_path, target_path):
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                except OSError:
                    pass
        raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Vendored BEN3 architecture (MIT, Prama LLC) - nn.Module definitions only.
# ---------------------------------------------------------------------------

class BaseDPTSegmentation(nn.Module):

    def __init__(self, num_classes=1, num_outputs: int = 3,
                 encoder_name: str = 'facebook/dinov3-vitb16-pretrain-lvd1689m',
                 features: int = 256, out_channels: Optional[List[int]] = None,
                 use_bn: bool = True, use_clstoken: bool = False):
        super().__init__()
        self.patch_size = 16
        self.encoder_name = encoder_name

        if encoder_name != 'facebook/dinov3-vitb16-pretrain-lvd1689m':
            raise ValueError(
                'This BEN3 checkpoint is built for facebook/dinov3-vitb16-pretrain-lvd1689m.'
            )

        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        encoder_config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            hidden_act='gelu',
            attention_dropout=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            num_register_tokens=4,
            pos_embed_shift=None,
            pos_embed_jitter=None,
            pos_embed_rescale=2.0,
        )
        self.encoder = DINOv3ViTModel(encoder_config)
        self.intermediate_layer_idx = {
            'facebook/dinov3-vitb16-pretrain-lvd1689m': [2, 5, 8, 11]
        }
        dim = self.encoder.config.hidden_size
        self.n_register_tokens = getattr(self.encoder.config, 'num_register_tokens', 4)
        out_channels = out_channels or [256, 512, 1024, 1024]
        self.seg_head = self._create_segmentation_head(
            nclass=num_classes,
            num_outputs=num_outputs,
            in_channels=dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            patch_size=self.patch_size,
        )

    def _create_segmentation_head(self, **kwargs):
        raise NotImplementedError

    def extract_intermediate_features(self, x):
        layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
        outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        features = []
        for layer_idx in layer_indices:
            hidden_state = hidden_states[layer_idx]
            if self.seg_head.use_clstoken:
                cls_token = hidden_state[:, 0]
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens, cls_token))
            else:
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens,))
        return features


class DPTSegmentation(BaseDPTSegmentation):

    def _create_segmentation_head(self, **kwargs):
        return DPTSegmentationHead(**kwargs)

    def forward(self, x):
        h, w = x.shape[-2:]
        features = self.extract_intermediate_features(x)
        patch_h, patch_w = (h // 16, w // 16)
        outputs = self.seg_head(features, patch_h, patch_w)
        return outputs


class BaseDPTSegmentationHead(nn.Module):

    def __init__(self, nclass, in_channels, num_outputs: int = 3, features=256,
                 use_bn=False, out_channels=[256, 512, 1024, 1024],
                 use_clstoken=False, patch_size=16):
        super().__init__()
        self.nclass = nclass
        self.patch_size = patch_size
        self.use_clstoken = use_clstoken
        self._init_projections(in_channels, out_channels)
        self._init_resize_layers(out_channels)
        self._init_readout_projections(in_channels, use_clstoken)
        self._init_dpt_components(out_channels, features, use_bn)
        self._init_output_heads(features, num_outputs)

    def _init_projections(self, in_channels, out_channels):
        self.projects = nn.ModuleList([nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0) for out_channel in out_channels])

    def _init_resize_layers(self, out_channels):
        self.resize_layers = nn.ModuleList([nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0), nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0), nn.Identity(), nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1)])

    def _init_readout_projections(self, in_channels, use_clstoken):
        if use_clstoken:
            self.readout_projects = nn.ModuleList([nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)])
        else:
            self.readout_projects = None

    def _init_dpt_components(self, out_channels, features, use_bn):
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

    def _init_output_heads(self, features, num_outputs):
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(features, 64), nn.ReLU(True), nn.Linear(64, num_outputs))

    def process_encoder_features(self, out_features, patch_h, patch_w):
        processed_features = []
        for i, feature_tuple in enumerate(out_features):
            if self.use_clstoken:
                patch_tokens, cls_token = (feature_tuple[0], feature_tuple[1])
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                patch_tokens = feature_tuple[0]
                x = patch_tokens
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            processed_features.append(x)
        return processed_features


class DPTSegmentationHead(BaseDPTSegmentationHead):

    def forward(self, out_features, patch_h, patch_w):
        processed_features = self.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = self.scratch.layer1_rn(processed_features[0])
        layer_2_rn = self.scratch.layer2_rn(processed_features[1])
        layer_3_rn = self.scratch.layer3_rn(processed_features[2])
        layer_4_rn = self.scratch.layer4_rn(processed_features[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return (pred_masks, aux_out)


def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape if len(in_shape) >= 4 else None
    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        out_shape4 = out_shape * 8 if len(in_shape) >= 4 else None
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch


class ResidualConvUnit(nn.Module):

    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock(nn.Module):

    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=False, size=None):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = 1
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = output + res
        output = self.resConfUnit2(output)
        if size is not None:
            modifier = {'size': size}
        elif self.size is not None:
            modifier = {'size': self.size}
        else:
            modifier = {'scale_factor': 2}
        output = F.interpolate(output, **modifier, mode='bilinear', align_corners=self.align_corners)
        output = self.out_conv(output)
        return output


def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(features, nn.ReLU(False), deconv=False, bn=use_bn, expand=False, align_corners=False, size=size)


class MultiMaskHead(nn.Module):

    def __init__(self, in_features: int, n_masks: int, inter_features: int = 32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.mask_heads = nn.ModuleList([nn.Sequential(nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True), nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0)) for _ in range(n_masks)])

    def forward(self, x, target_size):
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False, antialias=False)
        masks = []
        for head in self.mask_heads:
            mask = head(feat)
            masks.append(mask)
        return torch.cat(masks, dim=1)

# ---------------------------------------------------------------------------
# End of vendored architecture.
# ---------------------------------------------------------------------------


_model_cache = {}


def _load_ben3(checkpoint_path: str, device: torch.device, use_fp16: bool):
    """Load (and cache) a BEN3 checkpoint. safetensors preferred; legacy .pth
    loads with weights_only=True."""
    key = (checkpoint_path, str(device), use_fp16)
    if key in _model_cache:
        return _model_cache[key]

    dtype = torch.float16 if use_fp16 else torch.float32
    model = DPTSegmentation().eval()

    if checkpoint_path.lower().endswith(".safetensors"):
        if _load_safetensors is None:
            raise RuntimeError("safetensors is not installed in this environment.")
        state_dict = _load_safetensors(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # The official checkpoint serializes against transformers 4.x, where the
    # DINOv3 encoder layers live directly on the model (encoder.layer.N).
    # transformers 5.x nests them one level deeper (encoder.model.layer.N);
    # embeddings/norm are unchanged. Remap when the runtime expects the new layout.
    if any(k.startswith("encoder.layer.") for k in state_dict) and hasattr(model.encoder, "model"):
        state_dict = {
            ("encoder.model." + k[len("encoder."):]) if k.startswith("encoder.layer.") else k: v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model = model.to(device=device, dtype=dtype)

    # Keep only the most recent model cached - 900MB fp32 each.
    _model_cache.clear()
    _model_cache[key] = model
    return model


@torch.inference_mode()
def _ben3_forward(model, batch_nchw: torch.Tensor, device: torch.device,
                  use_fp16: bool) -> torch.Tensor:
    """One forward pass on a [B,3,1024,1024] batch scaled 0..1 (NOT yet
    normalized). Returns the best-hypothesis mask per image, [B,1024,1024]."""
    mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    base = (batch_nchw.to(device=device, dtype=torch.float32) - mean) / std

    if use_fp16 and device.type == "cuda":
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
    else:
        import contextlib
        ctx = contextlib.nullcontext()

    with ctx:
        pred_masks, aux_out = model(base)
        pred_masks = torch.sigmoid(pred_masks)
        best_idx = aux_out.argmax(dim=1)
        batch_idx = torch.arange(pred_masks.shape[0], device=pred_masks.device)
        best_mask = pred_masks[batch_idx, best_idx]
    return best_mask.float()


class StarBEN3BackgroundRemover(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="StarBEN3BackgroundRemover",
            display_name="⭐ Star BEN3 Background Remover",
            category="⭐StarNodes/Image And Latent",
            description=(
                "Background removal with PramaLLC's BEN3 (DINOv3 ViT-B/16 + DPT "
                "multi-hypothesis segmentation, MIT license). Each image is "
                "processed at the model's native 1024px; the mask is resized "
                "back to the input resolution. Outputs the foreground as an "
                "RGBA image plus the mask (soft edges preserved). Weights go "
                "into models/ben3/ - convert the official ben3.pth to "
                "ben3.safetensors (see the node docs)."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=_ben3_model_files(),
                               tooltip="BEN3 checkpoint from ComfyUI/models/ben3/ (safetensors preferred - the official ben3.pth converts losslessly)."),
                io.Boolean.Input("use_fp16", default=True, advanced=True,
                                 tooltip="Run the model in fp16 (half VRAM, much faster on CUDA). Turn off if you see artifacts or NaNs."),
                io.Int.Input("batch_chunk", default=4, min=1, max=32, advanced=True,
                             tooltip="How many images go through the network at once - lower this if you run out of VRAM on large batches."),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE",
                                tooltip="The foreground as RGBA - alpha channel carries the matte."),
                io.Mask.Output(display_name="MASK",
                               tooltip="Foreground mask, 1 = foreground. Soft edges preserved."),
            ],
        )

    @classmethod
    def execute(cls, image, model, use_fp16, batch_chunk) -> io.NodeOutput:
        files = _ben3_model_files()
        if model not in files:
            raise FileNotFoundError(
                f"BEN3 model '{model}' is not a known file in models/{BEN3_MODEL_DIR}/."
            )
        ckpt = os.path.join(folder_paths.models_dir, BEN3_MODEL_DIR,
                            model.replace("/", os.sep))

        if not os.path.isfile(ckpt):
            if model == BEN3_DEFAULT_FILE:
                _download_and_convert_ben3(ckpt)
            else:
                raise FileNotFoundError(
                    f"BEN3 model '{model}' not found in models/{BEN3_MODEL_DIR}/. "
                    f"Only '{BEN3_DEFAULT_FILE}' is auto-downloaded - place custom "
                    "checkpoints there manually."
                )

        device = comfy.model_management.get_torch_device()
        fp16 = bool(use_fp16) and device.type == "cuda"
        net = _load_ben3(ckpt, device, fp16)

        b, h, w, _c = image.shape
        # ComfyUI images are [B,H,W,C] 0..1 - to NCHW, resize to the native 1024.
        x = image.permute(0, 3, 1, 2).contiguous()
        x = F.interpolate(x, size=(BEN3_IMAGE_SIZE, BEN3_IMAGE_SIZE),
                          mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)

        masks = []
        for i in range(0, b, max(1, int(batch_chunk))):
            chunk = x[i:i + batch_chunk]
            masks.append(_ben3_forward(net, chunk, device, fp16))
        mask = torch.cat(masks, dim=0)  # [B,1024,1024]

        # Back to input resolution, then onto the image device/layout.
        mask = F.interpolate(mask.unsqueeze(1), size=(h, w),
                             mode="bilinear", align_corners=False)[:, 0]
        mask = mask.clamp(0.0, 1.0).to(image.device)

        rgba = torch.cat([image, mask.unsqueeze(-1)], dim=-1)
        return io.NodeOutput(rgba, mask)


class StarBEN3BackgroundRemoverAdvanced(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .star_kandinsky_image_sr import _scan_transformers, _vae_files
        return io.Schema(
            node_id="StarBEN3BackgroundRemoverAdvanced",
            display_name="⭐ Star BEN3 Background Remover Advanced",
            category="⭐StarNodes/Image And Latent",
            description=(
                "BEN3 background removal with an optional HQ mode: the image is "
                "first upscaled x2 with Kandinsky ImageSR, matted by BEN3 at the "
                "higher detail level, then (optionally) resized back. HQ mode "
                "sharpen mask edges noticeably on small and medium images - "
                "BEN3 always works at 1024px internally, so feeding it real "
                "detail instead of a blurry bicubic upscale gives it more to "
                "work with. With resize_back off you get the upscaled cutout "
                "at x2 - background removal and upscale in one pass."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=_ben3_model_files(),
                               tooltip="BEN3 checkpoint from ComfyUI/models/ben3/ - auto-downloaded on first use."),
                io.Boolean.Input("hq_mode", default=False,
                                 tooltip="Off = plain BEN3 (same as the basic node). On = Kandinsky x2 upscale before matting - sharper mask edges, much slower (one diffusion upscale per frame)."),
                io.Boolean.Input("resize_back", default=True,
                                 tooltip="HQ mode only: scale image and mask back to the input resolution after matting. Off = keep the x2 outputs (cutout + upscale in one)."),
                io.Boolean.Input("use_original_pixels", default=False,
                                 tooltip="HQ mode only: build the RGBA output from the ORIGINAL image pixels plus the improved mask, instead of Kandinsky's refined (slightly hallucinated) pixels. At x2 output the original is bicubic-upscaled; at 1x the pixels are bit-exact."),
                io.Combo.Input("transformer", options=_scan_transformers(), optional=True,
                               tooltip="HQ mode only: Kandinsky ImageSR transformer from models/diffusion_models (quantized versions recommended for VRAM)."),
                io.Combo.Input("vae", options=_vae_files(), optional=True,
                               tooltip="HQ mode only: the FLUX.1 VAE (ae.safetensors)."),
                io.Int.Input("creativity", default=4, min=0, max=8, advanced=True,
                             tooltip="HQ mode only: how much detail Kandinsky invents. 4 is the release default; lower = more faithful (better for matting)."),
                io.Boolean.Input("use_fp16", default=True, advanced=True,
                                 tooltip="Run BEN3 in fp16 (half VRAM, much faster on CUDA)."),
                io.Int.Input("batch_chunk", default=4, min=1, max=32, advanced=True,
                             tooltip="How many images go through BEN3 at once - lower if you run out of VRAM."),
                io.Int.Input("tile_batch_size", default=1, min=1, max=8, advanced=True,
                             tooltip="HQ mode only: Kandinsky tiles evaluated together - raise for speed if VRAM allows."),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE",
                                tooltip="The foreground as RGBA - alpha channel carries the matte."),
                io.Mask.Output(display_name="MASK",
                               tooltip="Foreground mask, 1 = foreground. Soft edges preserved."),
            ],
        )

    @classmethod
    def execute(cls, image, model, hq_mode, resize_back, use_original_pixels,
                transformer=None, vae=None,
                creativity=4, use_fp16=True, batch_chunk=4, tile_batch_size=1) -> io.NodeOutput:
        if not hq_mode:
            return StarBEN3BackgroundRemover.execute(
                image=image, model=model, use_fp16=use_fp16, batch_chunk=batch_chunk)

        if not transformer or not vae:
            raise ValueError(
                "HQ mode needs the Kandinsky ImageSR transformer and the FLUX VAE - "
                "connect/select both, or turn hq_mode off."
            )

        from .star_kandinsky_image_sr import (
            _load_transformer, _load_vae, _sr_one_image, CREATIVITY_TIMESTEPS,
        )

        files = _ben3_model_files()
        if model not in files:
            raise FileNotFoundError(
                f"BEN3 model '{model}' is not a known file in models/{BEN3_MODEL_DIR}/."
            )
        ckpt = os.path.join(folder_paths.models_dir, BEN3_MODEL_DIR,
                            model.replace("/", os.sep))
        if not os.path.isfile(ckpt):
            if model == BEN3_DEFAULT_FILE:
                _download_and_convert_ben3(ckpt)
            else:
                raise FileNotFoundError(
                    f"BEN3 model '{model}' not found in models/{BEN3_MODEL_DIR}/."
                )

        device = comfy.model_management.get_torch_device()
        fp16 = bool(use_fp16) and device.type == "cuda"
        ben3_net = _load_ben3(ckpt, device, fp16)
        sr_model = _load_transformer(transformer, device)
        vae_model = _load_vae(vae, device)
        timestep = CREATIVITY_TIMESTEPS[2][max(0, min(8, int(creativity)))]

        b, h, w, _c = image.shape
        frames = image.permute(0, 3, 1, 2)  # [B,3,H,W]
        if frames.shape[1] != 3:
            frames = frames[:, :3] if frames.shape[1] >= 3 else frames.repeat(1, 3, 1, 1)

        rgba_frames = []
        mask_frames = []
        for i in range(b):
            print(f"[StarBEN3HQ] frame {i + 1}/{b}: kandinsky x2 upscale", flush=True)
            up = _sr_one_image(sr_model, vae_model, frames[i], 2, timestep,
                               int(tile_batch_size), device)  # [3,2H,2W]
            uh, uw = up.shape[-2], up.shape[-1]

            x = F.interpolate(up.unsqueeze(0), size=(BEN3_IMAGE_SIZE, BEN3_IMAGE_SIZE),
                              mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            print(f"[StarBEN3HQ] frame {i + 1}/{b}: matting", flush=True)
            m2x = _ben3_forward(ben3_net, x, device, fp16)  # [1,1024,1024]
            m2x = F.interpolate(m2x.unsqueeze(1), size=(uh, uw),
                                mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0).cpu()

            out_h, out_w = (h, w) if resize_back else (uh, uw)

            if use_original_pixels:
                src = frames[i].float().cpu()
                if (src.shape[-2], src.shape[-1]) != (out_h, out_w):
                    frame_out = F.interpolate(src.unsqueeze(0), size=(out_h, out_w),
                                              mode="bicubic", align_corners=False,
                                              antialias=out_h < src.shape[-2])[0]
                else:
                    frame_out = src.clone()
            elif resize_back:
                frame_out = F.interpolate(up.unsqueeze(0), size=(out_h, out_w),
                                          mode="bicubic", align_corners=False, antialias=True)[0]
            else:
                frame_out = up

            if (uh, uw) != (out_h, out_w):
                mask_out = F.interpolate(m2x[None, None], size=(out_h, out_w),
                                         mode="bilinear", align_corners=False)[0, 0]
            else:
                mask_out = m2x

            frame_out = frame_out.clamp(0.0, 1.0).permute(1, 2, 0)  # [H,W,3]
            rgba_frames.append(torch.cat([frame_out, mask_out.clamp(0.0, 1.0).unsqueeze(-1)], dim=-1))
            mask_frames.append(mask_out.clamp(0.0, 1.0))

        rgba = torch.stack(rgba_frames).to(image.device)
        masks = torch.stack(mask_frames).to(image.device)
        return io.NodeOutput(rgba, masks)


NODE_CLASS_MAPPINGS = {
    "StarBEN3BackgroundRemover": StarBEN3BackgroundRemover,
    "StarBEN3BackgroundRemoverAdvanced": StarBEN3BackgroundRemoverAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarBEN3BackgroundRemover": "⭐ Star BEN3 Background Remover",
    "StarBEN3BackgroundRemoverAdvanced": "⭐ Star BEN3 Background Remover Advanced",
}


# The BEN3 architecture definitions above (BaseDPTSegmentation, DPTSegmentation,
# the segmentation heads, ResidualConvUnit, FeatureFusionBlock, MultiMaskHead)
# are adapted from PramaLLC/BEN3, MIT License:
#
# MIT License
# Copyright (c) 2026 Prama LLC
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
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
