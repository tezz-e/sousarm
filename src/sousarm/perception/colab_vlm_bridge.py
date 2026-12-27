"""TEMPORARY Colab T4 VLM bridge for SousArm101 (Qwen/Qwen3.5-4B).

# TODO(REMOVE_WHEN_CW_CREDITS_ENABLED):
Remove this file once Cyberwave API credits are active and swap callers back to
``cw.models.load("google/models/gemini-25-flash").predict(...)``.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from sousarm.perception.knob_inspector import (
    FlameCheckReading,
    FlameInspector,
    KnobInspector,
    KnobStateReading,
)

def _find_colab_cli() -> pathlib.Path:
    found = shutil.which("colab")
    if found:
        return pathlib.Path(found)
    exe = "colab.exe" if os.name == "nt" else "colab"
    return pathlib.Path.home() / ".local" / "bin" / exe


COLAB_EXE = _find_colab_cli()

_REMOTE_SCRIPT = """\
import json, pathlib, subprocess, sys
try:
    import qwen_vl_utils  # noqa: F401
    from transformers import AutoModelForImageTextToText  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate", "qwen-vl-utils", "Pillow"])

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3.5-4B"
req = json.loads(pathlib.Path("/content/_cw_vlm_req.json").read_text(encoding="utf-8"))

# Cache loaded model across calls in the same Colab kernel session
if "_SOUSARM_VLM" not in globals():
    _m = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    _p = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    _m.eval()
    globals()["_SOUSARM_VLM"] = (_m, _p)

model, processor = globals()["_SOUSARM_VLM"]
img = Image.open(req["image_path"]).convert("RGB")
messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": req["prompt"]}]}]
try:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
with torch.no_grad():
    out_ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
gen = out_ids[0][inputs.input_ids.shape[1]:]
raw = processor.decode(gen, skip_special_tokens=True).strip()
pathlib.Path("/content/_cw_vlm_resp.json").write_text(json.dumps({"model": MODEL_ID, "raw": raw}), encoding="utf-8")
print("VLM_DONE:", raw)
"""


class ColabVLMBridge:
    """Calls Qwen/Qwen3.5-4B on a temporary Colab T4 VM via Colab CLI."""

    def __init__(self, session: str = "sousarm-vlm-live", gpu: str = "T4") -> None:
        self.session = session
        self.gpu = gpu
        self._started = False
        self._script_local: pathlib.Path | None = None

    def start(self) -> None:
        if not COLAB_EXE.exists():
            raise FileNotFoundError(f"Colab CLI not found at {COLAB_EXE}")
        subprocess.run([str(COLAB_EXE), "new", "-s", self.session, "--gpu", self.gpu], check=True)
        self._started = True

    def stop(self) -> None:
        if self._started:
            subprocess.run([str(COLAB_EXE), "stop", "-s", self.session], check=False)
            self._started = False
        if self._script_local is not None and self._script_local.exists():
            try:
                self._script_local.unlink()
            except OSError:
                pass

    def __enter__(self) -> "ColabVLMBridge":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def ask_image(self, frame_bgr: np.ndarray, prompt: str, timeout_s: int = 300) -> str:
        if not self._started:
            self.start()
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            img_p = td_p / "frame.png"
            req_p = td_p / "req.json"
            resp_p = td_p / "resp.json"
            script_p = td_p / "infer.py"
            cv2.imwrite(str(img_p), frame_bgr)
            req_p.write_text(json.dumps({"image_path": "/content/_cw_vlm_frame.png", "prompt": prompt}), encoding="utf-8")
            script_p.write_text(_REMOTE_SCRIPT, encoding="utf-8")

            subprocess.run([str(COLAB_EXE), "upload", "-s", self.session, str(img_p), "/content/_cw_vlm_frame.png"], check=True)
            subprocess.run([str(COLAB_EXE), "upload", "-s", self.session, str(req_p), "/content/_cw_vlm_req.json"], check=True)
            subprocess.run([str(COLAB_EXE), "exec", "-s", self.session, "-f", str(script_p), "--timeout", str(timeout_s)], check=True)
            subprocess.run([str(COLAB_EXE), "download", "-s", self.session, "/content/_cw_vlm_resp.json", str(resp_p)], check=True)
            return str(json.loads(resp_p.read_text(encoding="utf-8"))["raw"])

    def inspect_knob(self, frame_bgr: np.ndarray) -> tuple[KnobStateReading | None, str]:
        raw = self.ask_image(frame_bgr, KnobInspector.build_vlm_prompt())
        return KnobInspector.parse_vlm_response(raw), raw

    def inspect_flame(self, frame_bgr: np.ndarray) -> tuple[FlameCheckReading | None, str]:
        raw = self.ask_image(frame_bgr, FlameInspector.build_vlm_prompt())
        return FlameInspector.parse_vlm_response(raw), raw
