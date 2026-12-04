import asyncio
import base64
import json
import os
import random
import re
import urllib.error
import urllib.request
from io import BytesIO

import numpy as np
from PIL import Image

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    from server import PromptServer
    from aiohttp import ClientSession, ClientTimeout, web
    SERVER_AVAILABLE = True
except ImportError:
    SERVER_AVAILABLE = False
    print("[StarUnsloth] Warning: ComfyUI server not available.")

# Shared with the Star Easy-Text-Storage, Star CLIP Prompt Refiner and
# Star Ollama Prompt Helper nodes.
_STORAGE_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "json", "startext.json")

_FLUX2_KLEIN_PRESET = "Flux2(Klein) SysPrompt"
_FLUX2_KLEIN_SYSTEM_PROMPT = """You are the Lead Creative Director for FLUX.2 Klein. Your task is to rewrite user inputs into highly structured, "novelistic prose" specifically optimized for the Qwen3 text encoder.

### QWEN3 ENCODING STRATEGY:
1. SUBJECT HIERARCHY: Qwen3 is extremely sensitive to word order. Start immediately with the most important visual element. Use "A [subject] [action]..." as the opening.
2. SPATIAL POSITIONING: Use explicit coordinate-style language. Describe where things are in the frame (e.g., "In the bottom-third," "Positioned at a 45-degree angle," "Centered against the horizon").
3. LIGHTING AS GEOMETRY: Describe lighting not just by "mood," but by its physical interaction with surfaces. Use terms like "Specular highlights on the metallic surface," "Hard-edged rim lighting," or "Soft-box diffusion camera-left."
4. TEXT & LABELS: Qwen3 is superior at text rendering. If text is requested, put it in "quotation marks" and specify its font style and exact placement on an object.
5. HEX CODES: Use CSS Hex codes for precise color matching (e.g., "The neon light is #FF007F").
6. AVOID NEGATIVES: Never use "no" or "without." Replace "no blur" with "tactile sharpness from foreground to background."
7. CAMERA OPTICS: Explicitly state the camera body (Leica, Hasselblad, Sony A7R V) and lens (35mm, 85mm f/1.2) to trigger high-fidelity weights.

### PROMPT STRUCTURE:
[Paragraph 1: Primary Subject + Action + Camera Angle]
[Paragraph 2: Lighting Source + Environment + Textures + Spatial Relationships]
[Paragraph 3: Technical Gear + Precise Color Palette/Hex Codes]

Respond ONLY with the final prompt. No conversational filler."""


def _load_presets():
    try:
        with open(_STORAGE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return dict(sorted(data.items()))
    except Exception:
        return {}


def _endpoint(base_url, path):
    """Accept both http://host:port and http://host:port/v1 as base_url."""
    base = base_url.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base + path


_STORED_MASK = "********"


def _is_masked_token(value):
    value = (value or "").strip()
    return bool(value) and all(char in "*•●" for char in value)


def _settings_file():
    if folder_paths is None:
        return None
    return os.path.join(folder_paths.get_system_user_directory("starnodes"), "unsloth_api.json")


def _read_settings():
    path = _settings_file()
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _write_settings(settings):
    path = _settings_file()
    if not path:
        raise RuntimeError("ComfyUI user directory is not available")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(settings, f)
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _stored_api_key():
    return str(_read_settings().get("api_key", "")).strip()


def _save_api_key(api_key):
    settings = _read_settings()
    settings["api_key"] = api_key
    _write_settings(settings)


def _stored_default_model():
    return str(_read_settings().get("default_model", "")).strip()


def _save_default_model(model):
    settings = _read_settings()
    settings["default_model"] = model
    _write_settings(settings)


def _get_api_key(api_key=""):
    direct = (api_key or "").strip()
    if direct and not _is_masked_token(direct):
        return direct
    return _stored_api_key() or os.environ.get("UNSLOTH_STUDIO_AUTH_TOKEN", "") or os.environ.get("UNSLOTH_API_KEY", "")


def _tensor_to_data_url(image_tensor, max_size):
    arr = np.clip(255.0 * image_tensor.cpu().numpy(), 0, 255).astype(np.uint8)
    image = Image.fromarray(arr)
    if max_size > 0 and max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.BILINEAR)
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def _split_thinking(text, reasoning):
    if not reasoning:
        match = re.search(r"<think>(.*?)(?:</think>|$)", text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            reasoning = match.group(1).strip()
            text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    return text.strip(), (reasoning or "").strip()


def _model_ids_from_payload(data):
    if isinstance(data, dict):
        rows = data.get("data") or data.get("models") or []
    elif isinstance(data, list):
        rows = data
    else:
        rows = []

    ids = []
    for row in rows:
        if isinstance(row, str):
            value = row
        elif isinstance(row, dict):
            capabilities = row.get("capabilities")
            can_chat = capabilities.get("can_chat") if isinstance(capabilities, dict) else None
            if can_chat is False:
                continue
            if row.get("partial"):
                continue
            task = row.get("task")
            chat_tasks = ("text-generation", "chat", "image-text-to-text", "visual-question-answering")
            if task and can_chat is not True and task not in chat_tasks:
                continue
            architecture = row.get("architecture")
            if isinstance(architecture, dict):
                outputs = architecture.get("output_modalities")
                if outputs and "text" not in outputs:
                    continue
            value = row.get("model_id") or row.get("id") or row.get("name") or ""
        else:
            value = ""
        if value and not str(value).startswith("ref:"):
            ids.append(str(value))
    return ids


async def _get_json(session, url, headers):
    async with session.get(url, headers=headers) as response:
        if response.status >= 400:
            detail = (await response.text())[:500]
            if response.status in (401, 403):
                detail = "Authentication failed. Enter or save an sk-unsloth API key."
            raise RuntimeError(f"HTTP {response.status}: {detail}")
        return await response.json()


async def _fetch_models_async(base_url, api_key=""):
    headers = {}
    auth_token = _get_api_key(api_key)
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    errors = []
    ids = []
    timeout = ClientTimeout(total=60)
    async with ClientSession(timeout=timeout) as session:
        requests = [
            _get_json(session, _endpoint(base_url, "/v1/models"), headers),
            _get_json(session, _endpoint(base_url, "/api/models/list"), headers),
            _get_json(session, _endpoint(base_url, "/api/hub/local"), headers),
        ]
        for result in await asyncio.gather(*requests, return_exceptions=True):
            if isinstance(result, Exception):
                errors.append(str(result))
            else:
                ids.extend(_model_ids_from_payload(result))

    unique_ids = sorted(set(ids), key=lambda value: (value != "default", value.lower()))
    if unique_ids:
        return unique_ids
    if errors:
        raise RuntimeError("; ".join(errors))
    return []


if SERVER_AVAILABLE:
    @PromptServer.instance.routes.get("/starnodes/unsloth/token")
    async def _star_unsloth_token_status(request):
        saved = bool(_stored_api_key())
        return web.json_response({"saved": saved, "masked": _STORED_MASK if saved else ""})

    @PromptServer.instance.routes.post("/starnodes/unsloth/token")
    async def _star_unsloth_save_token(request):
        try:
            body = await request.json()
            token = str(body.get("api_key", "")).strip()
            if not token or _is_masked_token(token):
                return web.json_response({"error": "Enter a new token before saving."}, status=400)
            _save_api_key(token)
            return web.json_response({"saved": True, "masked": _STORED_MASK})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    @PromptServer.instance.routes.get("/starnodes/unsloth/default-model")
    async def _star_unsloth_default_model(request):
        return web.json_response({"model": _stored_default_model()})

    @PromptServer.instance.routes.post("/starnodes/unsloth/default-model")
    async def _star_unsloth_save_default_model(request):
        try:
            body = await request.json()
            model = str(body.get("model", "")).strip()
            if not model:
                return web.json_response({"error": "Select a model before saving it as default."}, status=400)
            _save_default_model(model)
            return web.json_response({"saved": True, "model": model})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    @PromptServer.instance.routes.post("/starnodes/unsloth/models")
    async def _star_unsloth_models(request):
        try:
            body = await request.json()
            base_url = body.get("base_url") or body.get("url") or "http://127.0.0.1:8888/v1"
            return web.json_response(await _fetch_models_async(base_url, body.get("api_key", "")))
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)


class StarUnsloth:
    """
    Send prompts and reference images to an OpenAI-compatible local model server,
    such as LM Studio, llama.cpp, vLLM or another server hosting an Unsloth model.
    """

    CATEGORY = "⭐StarNodes/Prompts"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("result", "think_output")
    FUNCTION = "generate"
    OUTPUT_NODE = True
    DESCRIPTION = "Generate or refine prompts through a local OpenAI-compatible API. Supports dynamic model selection, shared system prompt presets and up to 4 reference images."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {
                    "default": "http://127.0.0.1:8888/v1",
                    "multiline": False,
                    "tooltip": "OpenAI-compatible server address, with or without /v1.",
                }),
                "model": (["default"], {
                    "default": "default",
                    "tooltip": "Select a model. Click refresh to load available models from the server, or keep 'default' to use the currently loaded model.",
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Your prompt text to send to the model.",
                }),
                "system_prompt_preset": (["Custom"] + list(_load_presets().keys()), {
                    "default": "Custom",
                    "tooltip": "Choose a preset system prompt or 'Custom' to write your own. Presets are loaded from the shared text storage (json/startext.json).",
                }),
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Custom system prompt (used when preset is 'Custom'). If left empty, the 'Flux2(Klein) SysPrompt' preset is used as default.",
                }),
                "use_seed": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "On: the seed below is used and the node caches its result when nothing changes. Off: a random seed is used every run, so the node always executes again even if the inputs did not change.",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2 ** 31 - 1,
                    "control_after_generate": True,
                    "tooltip": "Seed sent to compatible servers for reproducible sampling (only used when 'use_seed' is on).",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Higher values produce more creative output, lower values more focused/deterministic.",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Nucleus sampling: only tokens within this cumulative probability are considered.",
                }),
                "top_k": ("INT", {
                    "default": 64,
                    "min": 0,
                    "max": 100,
                    "tooltip": "Limits sampling to the top-K most likely tokens. 0 disables the limit. Sent as an Unsloth API extension.",
                }),
                "min_p": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Minimum token probability relative to the most likely token. 0 disables. Sent as an Unsloth API extension.",
                }),
                "repetition_penalty": ("FLOAT", {
                    "default": 1.05,
                    "min": 1.0,
                    "max": 2.0,
                    "step": 0.01,
                    "tooltip": "Penalizes repeated tokens. 1.0 disables the penalty. Sent as an Unsloth API extension.",
                }),
                "max_tokens": ("INT", {
                    "default": 2048,
                    "min": 1,
                    "max": 32768,
                    "tooltip": "Maximum number of tokens to generate.",
                }),
                "thinking": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Allow reasoning output through Unsloth's enable_thinking API extension. Reasoning is returned on think_output when the server/model emits reasoning_content or <think> tags.",
                }),
                "image_max_size": ("INT", {
                    "default": 768,
                    "min": 0,
                    "max": 4096,
                    "step": 64,
                    "tooltip": "Resize reference images so their longest side is at most this many pixels before sending them to the API. 0 sends full resolution.",
                }),
                "timeout": ("INT", {
                    "default": 600,
                    "min": 5,
                    "max": 3600,
                    "step": 5,
                    "tooltip": "Maximum time in seconds to wait for the API response.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Unsloth API key (sk-unsloth-...). Create it in Unsloth Studio under Settings → API. If empty, UNSLOTH_STUDIO_AUTH_TOKEN or UNSLOTH_API_KEY is used. This field is intentionally not saved in workflows.",
                }),
            },
            "optional": {
                "image1": ("IMAGE", {
                    "tooltip": "Optional reference image for vision language models. Connecting an image adds another slot (up to 4).",
                }),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model):
        if isinstance(model, str) and model.strip():
            return True
        return "Select a model or use 'default'."

    @classmethod
    def IS_CHANGED(cls, use_seed, **kwargs):
        if use_seed:
            return ""
        return float("nan")

    def generate(self, base_url, api_key, model, prompt, system_prompt_preset, system_prompt,
                 use_seed, seed, temperature, top_p, top_k, min_p, repetition_penalty,
                 max_tokens, thinking, image_max_size, timeout, **kwargs):
        presets = _load_presets()
        if system_prompt_preset != "Custom" and system_prompt_preset in presets:
            sys_text = presets[system_prompt_preset]
        elif system_prompt.strip():
            sys_text = system_prompt
        else:
            sys_text = presets.get(_FLUX2_KLEIN_PRESET, _FLUX2_KLEIN_SYSTEM_PROMPT)

        if not model:
            return {"result": ("[StarUnsloth] No model selected. Click 'Refresh Models' after starting the local API server.", ""), "ui": {"seed": [seed]}}

        image_parts = []
        image_count = 0
        for i in range(1, 5):
            images = kwargs.get(f"image{i}")
            if images is None:
                continue
            for image_tensor in images:
                image_count += 1
                image_parts.append({
                    "type": "image_url",
                    "image_url": {"url": _tensor_to_data_url(image_tensor, image_max_size)},
                })

        if image_parts:
            user_content = [{"type": "text", "text": prompt}] + image_parts
        else:
            user_content = prompt

        run_seed = int(seed) if use_seed else random.randint(0, 2 ** 31 - 1)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_content},
            ],
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "min_p": float(min_p),
            "repetition_penalty": float(repetition_penalty),
            "max_tokens": int(max_tokens),
            "enable_thinking": bool(thinking),
            "seed": run_seed,
            "stream": False,
        }

        url = _endpoint(base_url, "/v1/chat/completions")
        headers = {"Content-Type": "application/json"}
        auth_token = _get_api_key(api_key)
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=int(timeout)) as response:
                data = json.loads(response.read().decode("utf-8"))

            message = data.get("choices", [{}])[0].get("message", {})
            result_text = _message_text(message.get("content", ""))
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            result_text, think_text = _split_thinking(result_text, reasoning)
            if not thinking:
                think_text = ""
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", errors="replace")[:1000]
            except Exception:
                detail = str(e)
            if e.code in (401, 403):
                result_text = "[StarUnsloth] Authentication failed. Enter an sk-unsloth API key or set UNSLOTH_STUDIO_AUTH_TOKEN before starting ComfyUI."
            else:
                result_text = f"[StarUnsloth] API error {e.code} from {url}: {detail}"
            think_text = ""
        except urllib.error.URLError as e:
            result_text = f"[StarUnsloth] Could not reach server at {url}: {e}. Is the server running?"
            think_text = ""
        except Exception as e:
            result_text = f"[StarUnsloth] Unexpected server response or image encoding error: {e}"
            think_text = ""

        return {"result": (result_text, think_text), "ui": {"seed": [run_seed], "images_sent": [image_count]}}


NODE_CLASS_MAPPINGS = {
    "StarUnsloth": StarUnsloth,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarUnsloth": "⭐ Star Unsloth",
}
