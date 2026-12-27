"""Verify Qwen/Qwen3.5-4B on: (1) new burner_active prompt (5/5 test) & (2) stove knob ON/OFF + angle."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "transformers>=4.51", "accelerate", "qwen-vl-utils", "pillow",
])

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3.5-4B"
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto", trust_remote_code=True
)
model.eval()

BURNER_PROMPT = (
    "Look closely at the stove burner directly under or around the cooking pot (or on the burner plate). "
    "Set burner_active to true if you see ANY active heat source: a blue gas flame, an orange/yellow flame, "
    "OR a glowing red/orange electric/radiant/ceramic heating ring or coil. "
    "Return ONLY valid JSON with keys: "
    "burner_active (bool), heat_type ('gas_flame'|'glowing_element'|'none'), "
    "heat_color ('blue'|'red'|'orange'|'none'), confidence (0.0 to 1.0), reason (string)."
)

KNOB_PROMPT = (
    "Inspect the stove control knob(s) visible in this image. "
    "Identify: (1) knob_shape ('fin', 'dial_dot', 'bar'), "
    "(2) pointer_axis_deg (0=horizontal, 90=vertical), "
    "(3) off_mark_detected (true/false if an 'OFF' or '0' label is visible), "
    "(4) is_on (true if knob is turned away from vertical/OFF or if indicator LED is lit), "
    "(5) confidence (0.0 to 1.0). Return ONLY valid JSON with those keys."
)

TASKS = [
    ("lit_gas_stove", "/content/flame_check_lit_gas.png", "burner", BURNER_PROMPT, True),
    ("unlit_gas_stove", "/content/flame_check_unlit_gas.png", "burner", BURNER_PROMPT, False),
    ("milk_boiling_over_induction", "/content/milk_boiling_over_induction.jpg", "burner", BURNER_PROMPT, True),
    ("electric_coil_hotplate", "/content/electric_coil_hotplate.jpg", "burner", BURNER_PROMPT, False),
    ("electric_stove", "/content/electric_stove.jpg", "burner", BURNER_PROMPT, False),
    ("cw_knob_on_90deg", "/content/02_scan_stove.png", "knob", KNOB_PROMPT, True),
    ("cw_knob_off_1deg", "/content/07_flame_peek.png", "knob", KNOB_PROMPT, False),
    ("real_unlit_judge_knob", "/content/flame_check_unlit_gas.png", "knob", KNOB_PROMPT, False),
    ("real_lit_4burner_knob", "/content/flame_check_lit_gas.png", "knob", KNOB_PROMPT, True),
]

out = []
for name, path, kind, prompt, expected in TASKS:
    img = Image.open(path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    try:
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    raw = processor.decode(ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"=== {name} [{kind}] expect={expected} ===\n{raw}\n", flush=True)
    out.append({"image": name, "kind": kind, "expected": expected, "raw_response": raw})

pathlib.Path("/content/qwen35_burner_and_knobs_report.json").write_text(
    json.dumps({"model": MODEL_ID, "results": out}, indent=2), encoding="utf-8"
)
print("SAVED /content/qwen35_burner_and_knobs_report.json", flush=True)
