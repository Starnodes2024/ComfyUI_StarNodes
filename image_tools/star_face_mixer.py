"""Star Face Mixer - blend several face identities into one.

Mixes the insightface embeddings of up to 4 sources (connected face images
and/or saved .safetensors face models) by weight, swaps the mixed identity
onto the base portrait and returns it as IMAGE - typically connected to the
reference_image input of a face detailer / identity-swap workflow.
"""

import logging

import numpy as np

from .star_fast_face_swapper import (Face, _analyze, _bgr_to_tensor,
                                   _face_models, _INTERP, _load_face_model,
                                   _ORDER, _parse_indices, _paste_face,
                                   _pick_face, _restore_face, _restore_models,
                                   _swap_models, _swapper, _tensor_to_bgr,
                                   onnxruntime)

_SLOTS = 4


class StarFaceMixer:
    """Weighted mix of face identities (images + saved face models)."""

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "image": ("IMAGE",),
            "face_index": ("STRING", {"default": "0"}),
            "faces_order": (list(_ORDER), {"default": "large-small"}),
            "swap_model": (_swap_models(), {"default": "reswapper_256-1567500.onnx"}),
            "face_restore": (_restore_models(), {"default": "GFPGANv1.4.onnx"}),
            "restore_visibility": ("FLOAT", {"default": 1.0, "min": 0.0,
                                             "max": 1.0, "step": 0.05}),
            "codeformer_weight": ("FLOAT", {"default": 0.5, "min": 0.0,
                                            "max": 1.0, "step": 0.001}),
            "interpolation": (list(_INTERP), {"default": "Bicubic"}),
            "device": (["cpu", "gpu", "auto"], {"default": "cpu"}),
        }
        for i in range(1, _SLOTS + 1):
            req["saved_face_%d" % i] = (["none"] + _face_models(),
                                        {"default": "none"})
            req["weight_%d" % i] = ("FLOAT", {"default": 1.0, "min": 0.0,
                                              "max": 1.0, "step": 0.05})
        opt = {"source_image_%d" % i: ("IMAGE",) for i in range(1, _SLOTS + 1)}
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "⭐StarNodes/Image And Latent"

    def execute(self, image, face_index, faces_order, swap_model, face_restore,
                restore_visibility, codeformer_weight, interpolation, device,
                saved_face_1="none", weight_1=1.0, source_image_1=None,
                saved_face_2="none", weight_2=1.0, source_image_2=None,
                saved_face_3="none", weight_3=1.0, source_image_3=None,
                saved_face_4="none", weight_4=1.0, source_image_4=None):
        if onnxruntime is None:
            raise ImportError("[Star Face Mixer] requires 'insightface', 'onnx' "
                              "and 'onnxruntime' (see requirements.txt)")
        bgr = _tensor_to_bgr(image[0])
        base_faces = _analyze(bgr, device=device)
        if not base_faces:
            raise ValueError("[Star Face Mixer] no face found in the base image")
        base_face = _pick_face(base_faces, _parse_indices(face_index)[0],
                               faces_order, "no", "base")

        emb, total, parts = None, 0.0, []
        sources = ((source_image_1, saved_face_1, weight_1),
                   (source_image_2, saved_face_2, weight_2),
                   (source_image_3, saved_face_3, weight_3),
                   (source_image_4, saved_face_4, weight_4))
        for i, (src_img, saved, weight) in enumerate(sources, 1):
            if weight <= 0.0:
                continue
            label = None
            if src_img is not None:
                src_faces = _analyze(_tensor_to_bgr(src_img[0]), device=device)
                if not src_faces:
                    raise ValueError("[Star Face Mixer] no face found in "
                                     "source_image_%d" % i)
                e = _pick_face(src_faces, 0, "large-small", "no",
                               "source %d" % i).normed_embedding
                label = "image_%d" % i
            elif saved != "none":
                e = _load_face_model(saved).normed_embedding
                label = saved.rsplit(".", 1)[0]
            if label is None:
                continue
            emb = e * weight if emb is None else emb + e * weight
            total += weight
            parts.append("%.2fx%s" % (weight, label))

        if emb is None or total <= 0.0:
            raise ValueError("[Star Face Mixer] connect at least one "
                             "source_image or select a saved_face with weight > 0")
        emb = (emb / np.linalg.norm(emb)).astype(np.float32)
        logging.info("[Star Face Mixer] mixing %s", " + ".join(parts))

        mixed_face = Face(embedding=emb)
        swapper = _swapper(swap_model, device)
        if face_restore != "none":
            crop, M = swapper.get(bgr, base_face, mixed_face, paste_back=False)
            restored, scale = _restore_face(crop, face_restore,
                                            restore_visibility,
                                            codeformer_weight, interpolation,
                                            device)
            bgr = _paste_face(bgr, restored, M * scale)
        else:
            bgr = swapper.get(bgr, base_face, mixed_face)
        return (_bgr_to_tensor(bgr).unsqueeze(0),)


NODE_CLASS_MAPPINGS = {
    "StarFaceMixer": StarFaceMixer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarFaceMixer": "⭐ Star Face Mixer",
}
