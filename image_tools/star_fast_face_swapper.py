import glob
import hashlib
import logging
import os
import urllib.request

import cv2
import numpy as np
import torch

import folder_paths
from comfy.utils import ProgressBar

try:
    import onnxruntime
    from insightface.app import FaceAnalysis
    from insightface.app.common import Face
    from insightface.model_zoo.inswapper import INSwapper
except ImportError:
    onnxruntime = None

_MODELS_DIR = folder_paths.models_dir
_INSIGHTFACE_DIR = os.path.join(_MODELS_DIR, "insightface")
_FACE_MODEL_DIRS = (
    os.path.join(_MODELS_DIR, "faces"),
    os.path.join(_MODELS_DIR, "reactor", "faces"),
)
_HF_BASE = "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/"

# known models -> (subdir under models/, (download urls))
_KNOWN_MODELS = {
    "inswapper_128.onnx": ("insightface", (
        "https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx",
        _HF_BASE + "inswapper_128.onnx")),
    "inswapper_128_fp16.onnx": ("insightface", (_HF_BASE + "inswapper_128_fp16.onnx",)),
    "reswapper_128.onnx": ("reswapper", (_HF_BASE + "reswapper_128.onnx",)),
    "reswapper_256.onnx": ("reswapper", (_HF_BASE + "reswapper_256.onnx",)),
    "reswapper_256-1567500.onnx": ("reswapper", (_HF_BASE + "reswapper_256-1567500.onnx",)),
    "GFPGANv1.3.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/GFPGANv1.3.onnx",)),
    "GFPGANv1.4.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/GFPGANv1.4.onnx",)),
    "GPEN-BFR-512.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/GPEN-BFR-512.onnx",)),
    "GPEN-BFR-1024.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/GPEN-BFR-1024.onnx",)),
    "GPEN-BFR-2048.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/GPEN-BFR-2048.onnx",)),
    "RestoreFormer_PP.onnx": ("facerestore_models", (_HF_BASE + "facerestore_models/RestoreFormer_PP.onnx",)),
}

if "facerestore_models" not in folder_paths.folder_names_and_paths:
    _restore_dir = os.path.join(_MODELS_DIR, "facerestore_models")
    os.makedirs(_restore_dir, exist_ok=True)
    folder_paths.add_model_folder_path("facerestore_models", _restore_dir)
if "faces" not in folder_paths.folder_names_and_paths:
    os.makedirs(_FACE_MODEL_DIRS[0], exist_ok=True)
    folder_paths.add_model_folder_path("faces", _FACE_MODEL_DIRS[0])

_FACE_KEYS = ("bbox", "kps", "det_score", "landmark_3d_68", "pose",
              "landmark_2d_106", "embedding", "gender", "age")

_ORDER = {
    "left-right": lambda f: f.bbox[0],
    "right-left": lambda f: -f.bbox[0],
    "top-bottom": lambda f: f.bbox[1],
    "bottom-top": lambda f: -f.bbox[1],
    "small-large": lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    "large-small": lambda f: -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
}

_INTERP = {"Bicubic": cv2.INTER_CUBIC, "Bilinear": cv2.INTER_LINEAR,
           "Nearest": cv2.INTER_NEAREST, "Lanczos": cv2.INTER_LANCZOS4}

_ANALYZERS = {}
_SWAPPERS = {}
_RESTORE_SESSIONS = {}
_SOURCE_CACHE = {"hash": None, "faces": None}


def _providers(device="cpu"):
    available = onnxruntime.get_available_providers()
    cpu = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else []
    gpu = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                       "CoreMLExecutionProvider", "ROCMExecutionProvider")
           if p in available]
    if device == "cpu" or not gpu:
        if device == "gpu" and not gpu:
            logging.warning("[Star Fast Face Swapper] GPU requested but no GPU "
                            "execution provider found - install onnxruntime-gpu "
                            "(NVIDIA) or onnxruntime-directml (AMD/Intel/any DX12 "
                            "GPU). Falling back to CPU.")
        return cpu or available
    return gpu + cpu


def _swap_models():
    models = {n for n, (sub, _) in _KNOWN_MODELS.items() if sub != "facerestore_models"}
    for sub in ("insightface", "reswapper"):
        for p in glob.glob(os.path.join(_MODELS_DIR, sub, "*.onnx")):
            models.add(os.path.basename(p))
    return sorted(models)


def _download(name):
    sub, urls = _KNOWN_MODELS[name]
    target_dir = os.path.join(_MODELS_DIR, sub)
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, name)
    for url in urls:
        try:
            logging.info("[Star Face Swapper] downloading %s", url)
            urllib.request.urlretrieve(url, target)
            return target
        except Exception as e:
            logging.warning("[Star Face Swapper] download failed from %s: %s", url, e)
    raise ValueError("[Star Face Swapper] could not download '%s' - download it "
                     "manually into models/%s" % (name, sub))


def _face_models():
    names = set()
    for d in _FACE_MODEL_DIRS:
        for p in glob.glob(os.path.join(d, "*.safetensors")):
            names.add(os.path.basename(p))
    return ["none"] + sorted(names)


def _restore_models():
    models = {n for n, (sub, _) in _KNOWN_MODELS.items() if sub == "facerestore_models"}
    files = folder_paths.get_filename_list("facerestore_models")
    return ["none"] + sorted(models | {f for f in files if f.lower().endswith(".onnx")})


def _analyzer(det_size, device="cpu"):
    key = (det_size[0], device)
    app = _ANALYZERS.get(key)
    if app is None:
        app = FaceAnalysis(name="buffalo_l", root=_INSIGHTFACE_DIR,
                           providers=_providers(device))
        _ANALYZERS[key] = app
    app.prepare(ctx_id=0, det_size=det_size)
    return app


def _analyze(img_bgr, det_size=(640, 640), device="cpu"):
    faces = _analyzer(det_size, device).get(img_bgr)
    if not faces and det_size[0] > 320:
        logging.info("[Star Face Swapper] no faces at det_size %d, retrying at %d",
                     det_size[0], det_size[0] // 2)
        return _analyze(img_bgr, (det_size[0] // 2, det_size[1] // 2), device)
    return faces


def _swap_model_path(name):
    for sub in ("insightface", "reswapper"):
        path = os.path.join(_MODELS_DIR, sub, name)
        if os.path.exists(path):
            return path
    if name in _KNOWN_MODELS:
        return _download(name)
    raise ValueError("[Star Face Swapper] swap model '%s' not found - put an "
                     "inswapper .onnx into models/insightface" % name)


def _swapper(name, device="cpu"):
    key = (name, device)
    swapper = _SWAPPERS.get(key)
    if swapper is None:
        path = _swap_model_path(name)
        session = onnxruntime.InferenceSession(path, providers=_providers(device))
        swapper = INSwapper(path, session=session)
        _SWAPPERS[key] = swapper
    return swapper


def _restore_session(name, device="cpu"):
    key = (name, device)
    session = _RESTORE_SESSIONS.get(key)
    if session is None:
        path = folder_paths.get_full_path("facerestore_models", name)
        if path is None:
            if name not in _KNOWN_MODELS:
                raise ValueError("[Star Face Swapper] restore model not found: %s" % name)
            path = _download(name)
        session = onnxruntime.InferenceSession(path, providers=_providers(device))
        _RESTORE_SESSIONS[key] = session
    return session


def _gender_of(face):
    g = getattr(face, "gender", -1)
    if isinstance(g, str):
        return 1 if g.upper().startswith("M") else 0
    return int(g)


def _pick_face(faces, index, order, gender, label):
    ordered = sorted(faces, key=_ORDER[order])
    if index >= len(ordered):
        logging.warning("[Star Face Swapper] %s face index %d out of range - %d face(s) found",
                        label, index, len(ordered))
        return None
    face = ordered[index]
    if gender != "no":
        want = 0 if gender == "female" else 1
        if _gender_of(face) != want:
            logging.info("[Star Face Swapper] %s face %d skipped - gender mismatch",
                         label, index)
            return None
    return face


def _parse_indices(text):
    idx = [int(x) for x in text.strip(",").split(",") if x.strip().isnumeric()]
    return idx or [0]


def _tensor_to_bgr(t):
    a = (t.cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR)


def _bgr_to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)


def _restore_face(crop, model_name, visibility, weight, interp, device="cpu"):
    session = _restore_session(model_name, device)
    face_size = session.get_inputs()[0].shape[2]
    if not isinstance(face_size, int) or face_size <= 0:
        face_size = 512
    scale = face_size / crop.shape[0]
    resized = cv2.resize(crop, (face_size, face_size), interpolation=_INTERP[interp])
    inputs = {}
    for inp in session.get_inputs():
        if inp.name == "input":
            blob = resized[:, :, ::-1].astype(np.float32) / 255.0
            blob = (blob - 0.5) / 0.5
            inputs[inp.name] = blob.transpose(2, 0, 1)[None]
        elif inp.name == "weight":
            inputs[inp.name] = np.asarray(weight, dtype=np.double)
    out = session.run(None, inputs)[0][0]
    restored = np.clip(out, -1.0, 1.0)
    restored = ((restored + 1.0) * 127.5).round().astype(np.uint8)
    restored = restored.transpose(1, 2, 0)[:, :, ::-1]
    if visibility < 1.0:
        restored = resized.astype(np.float32) * (1.0 - visibility) + restored * visibility
    return restored.astype(np.uint8), scale


def _paste_face(img, face_crop, M):
    inv = cv2.invertAffineTransform(M)
    h, w = img.shape[:2]
    warped = cv2.warpAffine(face_crop, inv, (w, h), flags=cv2.INTER_CUBIC,
                            borderValue=0.0)
    mask = np.full(face_crop.shape[:2], 255, dtype=np.float32)
    mask = cv2.warpAffine(mask, inv, (w, h), borderValue=0.0)
    mask[mask > 20] = 255
    ys, xs = np.where(mask == 255)
    if ys.size == 0:
        return img
    mask_size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k = max(mask_size // 10, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
    k = max(mask_size // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)
    mask = (mask / 255.0)[:, :, None]
    merged = mask * warped.astype(np.float32) + (1.0 - mask) * img.astype(np.float32)
    return merged.astype(np.uint8)


def _save_face_model(face, name):
    from safetensors.torch import save_file
    os.makedirs(_FACE_MODEL_DIRS[0], exist_ok=True)
    path = os.path.join(_FACE_MODEL_DIRS[0], name + ".safetensors")
    tensors = {}
    for key in _FACE_KEYS:
        v = face.get(key)
        if v is None:
            continue
        tensors[key] = torch.as_tensor(np.asarray(v, dtype=np.float32))
    save_file(tensors, path)
    logging.info("[Star Face Swapper] face model saved to %s", path)


def _load_face_model(name):
    from safetensors.torch import load_file
    for d in _FACE_MODEL_DIRS:
        path = os.path.join(d, name)
        if os.path.exists(path):
            face = Face()
            for k, v in load_file(path).items():
                a = v.numpy()
                face[k] = a.item() if a.ndim == 0 else a
            return face
    raise ValueError("[Star Face Swapper] face model not found: %s" % name)


class StarFastFaceSwapper:
    """Face swap via insightface (buffalo_l detection + inswapper_128),
    optional ONNX face restore boost. No external node packs required."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_image": ("IMAGE",),
                "swap_model": (_swap_models(), {"default": "reswapper_256-1567500.onnx"}),
                "face_index": ("STRING", {"default": "0"}),
                "source_face_index": ("STRING", {"default": "0"}),
                "faces_order": (list(_ORDER), {"default": "large-small"}),
                "faces_order_source": (list(_ORDER), {"default": "large-small"}),
                "max_faces": ("INT", {"default": 0, "min": 0, "max": 128}),
                "detect_gender_input": (["no", "female", "male"],),
                "detect_gender_source": (["no", "female", "male"],),
                "face_model": (_face_models(),),
                "face_restore": (_restore_models(), {"default": "GFPGANv1.4.onnx"}),
                "restore_visibility": ("FLOAT", {"default": 1.0, "min": 0.0,
                                                 "max": 1.0, "step": 0.05}),
                "codeformer_weight": ("FLOAT", {"default": 0.5, "min": 0.0,
                                                "max": 1.0, "step": 0.001}),
                "interpolation": (list(_INTERP), {"default": "Bicubic"}),
                "device": (["cpu", "gpu", "auto"], {"default": "cpu"}),
            },
            "optional": {
                "source_image": ("IMAGE",),
                "save_face_as": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "⭐StarNodes/Image And Latent"

    def execute(self, input_image, swap_model, face_index, source_face_index,
                faces_order, faces_order_source, max_faces, detect_gender_input,
                detect_gender_source, face_model, face_restore,
                restore_visibility, codeformer_weight, interpolation, device,
                source_image=None, save_face_as=""):
        if onnxruntime is None:
            raise ImportError("[Star Face Swapper] requires 'insightface', 'onnx' "
                              "and 'onnxruntime' - see requirements.txt")

        if face_model != "none":
            source_faces = [_load_face_model(face_model)]
            logging.info("[Star Face Swapper] using saved face model '%s'", face_model)
        elif source_image is not None:
            src_bgr = _tensor_to_bgr(source_image[0])
            src_hash = hashlib.md5(src_bgr.tobytes()).hexdigest()
            if src_hash != _SOURCE_CACHE["hash"]:
                _SOURCE_CACHE["faces"] = _analyze(src_bgr, device=device)
                _SOURCE_CACHE["hash"] = src_hash
            source_faces = []
            for idx in _parse_indices(source_face_index):
                face = _pick_face(_SOURCE_CACHE["faces"], idx, faces_order_source,
                                  detect_gender_source, "source")
                if face is not None:
                    source_faces.append(face)
        else:
            raise ValueError("[Star Face Swapper] connect a source_image or "
                             "choose a saved face_model")

        if not source_faces:
            raise ValueError("[Star Face Swapper] no usable source face - check "
                             "source_face_index / gender filter")

        if save_face_as.strip() and face_model == "none":
            _save_face_model(source_faces[0], save_face_as.strip())

        swapper = _swapper(swap_model, device)
        target_idx = _parse_indices(face_index)
        if max_faces > 0:
            target_idx = target_idx[:max_faces]

        output = []
        pbar = ProgressBar(input_image.shape[0])
        for i in range(input_image.shape[0]):
            bgr = _tensor_to_bgr(input_image[i])
            target_faces = _analyze(bgr, device=device)
            if not target_faces:
                logging.warning("[Star Face Swapper] frame %d: no face found, "
                                "passing through", i)
                output.append(input_image[i])
                continue
            result, src_i, swapped = bgr, 0, 0
            for idx in target_idx:
                target_face = _pick_face(target_faces, idx, faces_order,
                                         detect_gender_input, "target")
                if target_face is None:
                    continue
                source_face = source_faces[src_i % len(source_faces)]
                if face_restore != "none":
                    crop, M = swapper.get(result, target_face, source_face,
                                          paste_back=False)
                    restored, scale = _restore_face(crop, face_restore,
                                                    restore_visibility,
                                                    codeformer_weight, interpolation,
                                                    device)
                    result = _paste_face(result, restored, M * scale)
                else:
                    result = swapper.get(result, target_face, source_face)
                swapped += 1
                src_i += 1
            logging.info("[Star Face Swapper] frame %d: %d face(s) swapped",
                         i, swapped)
            output.append(_bgr_to_tensor(result))
            pbar.update(1)

        return (torch.stack(output),)


NODE_CLASS_MAPPINGS = {
    "StarFastFaceSwapper": StarFastFaceSwapper,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarFastFaceSwapper": "⭐ Star Fast Face Swapper",
}
