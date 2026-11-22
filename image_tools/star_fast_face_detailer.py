import logging

import cv2
import numpy as np
import torch

from comfy.utils import ProgressBar

from .star_fast_face_swapper import (
    _ORDER,
    _analyze,
    _bgr_to_tensor,
    _paste_face,
    _restore_face,
    _restore_models,
    _restore_session,
    _tensor_to_bgr,
)

# FFHQ-aligned template (512px) the GFPGAN/GPEN restore models were trained on
_FFHQ_TEMPLATE_512 = np.array([
    [192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
    [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)

_PAD_COLOR = (135, 133, 132)


def _align_face(img_bgr, kps, face_size):
    dst = _FFHQ_TEMPLATE_512 * (face_size / 512.0)
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, dtype=np.float32), dst,
                                       method=cv2.LMEDS)
    if M is None:
        return None, None
    padded = cv2.copyMakeBorder(img_bgr, face_size, face_size, face_size,
                                face_size, cv2.BORDER_CONSTANT, value=_PAD_COLOR)
    # M maps original -> crop; shift it to padded -> crop for the crop warp,
    # and return the original -> crop matrix for the paste-back
    M_pad = M.copy()
    M_pad[:, 2] -= M[:, :2] @ np.array([face_size, face_size], np.float32)
    crop = cv2.warpAffine(padded, M_pad, (face_size, face_size))
    return crop, M


def _parse_face_index(text, count):
    text = text.strip().lower()
    if text in ("", "all", "*"):
        return list(range(count))
    return [int(x) for x in text.strip(",").split(",")
            if x.strip().isnumeric() and int(x) < count]


class StarFastFaceDetailer:
    """Restores/enhances every detected face with a GFPGAN/GPEN-class ONNX
    model - no swap, no extra inputs. Face-aware detailer for big images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "restore_model": (_restore_models(), {"default": "GFPGANv1.4.onnx"}),
                "face_index": ("STRING", {"default": "all"}),
                "faces_order": (list(_ORDER), {"default": "large-small"}),
                "max_faces": ("INT", {"default": 0, "min": 0, "max": 128}),
                "det_size": ([320, 640, 1024], {"default": 640}),
                "restore_visibility": ("FLOAT", {"default": 1.0, "min": 0.0,
                                                 "max": 1.0, "step": 0.05}),
                "codeformer_weight": ("FLOAT", {"default": 0.5, "min": 0.0,
                                                "max": 1.0, "step": 0.001}),
                "device": (["cpu", "gpu", "auto"], {"default": "cpu"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "⭐StarNodes/Image And Latent"

    def execute(self, image, restore_model, face_index, faces_order, max_faces,
                det_size, restore_visibility, codeformer_weight, device):
        if restore_model == "none":
            return (image,)

        session = _restore_session(restore_model, device)
        face_size = session.get_inputs()[0].shape[2]
        if not isinstance(face_size, int) or face_size <= 0:
            face_size = 512

        output = []
        pbar = ProgressBar(image.shape[0])
        for i in range(image.shape[0]):
            bgr = _tensor_to_bgr(image[i])
            faces = _analyze(bgr, (det_size, det_size), device)
            if not faces:
                logging.warning("[Star Fast Face Detailer] frame %d: no face "
                                "found, passing through", i)
                output.append(image[i])
                continue
            ordered = sorted(faces, key=_ORDER[faces_order])
            indices = _parse_face_index(face_index, len(ordered))
            if max_faces > 0:
                indices = indices[:max_faces]
            result, done = bgr, 0
            for idx in indices:
                crop, M = _align_face(result, ordered[idx].kps, face_size)
                if crop is None:
                    continue
                restored, _ = _restore_face(crop, restore_model,
                                            restore_visibility,
                                            codeformer_weight, "Bicubic", device)
                result = _paste_face(result, restored, M)
                done += 1
            logging.info("[Star Fast Face Detailer] frame %d: %d face(s) "
                         "restored (%d found)", i, done, len(faces))
            output.append(_bgr_to_tensor(result))
            pbar.update(1)

        return (torch.stack(output),)


NODE_CLASS_MAPPINGS = {
    "StarFastFaceDetailer": StarFastFaceDetailer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarFastFaceDetailer": "⭐ Star Fast Face Detailer",
}
