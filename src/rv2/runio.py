"""加载训练运行或零训练推理变体（runs/<name>/meta_infer.json：源运行 + 推理期属性开关）。"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from .models import build_model
from .windows import N_CH

ROOT = Path(__file__).resolve().parents[2]
WORDS = ("soft", "firm", "haar", "b3")


def apply_toggles(model, toggles):
    for t in toggles:
        path, val = t.split("=", 1)
        obj = model
        *parents, attr = path.split(".")
        for p in parents:
            obj = getattr(obj, p)
        if not hasattr(obj, attr):
            raise AttributeError(f"未知属性 {path}")
        setattr(obj, attr, val if val in WORDS else ast.literal_eval(val))
    return model


def load_run_model(run: str, toggles=()):
    """run 为训练运行名，或含 meta_infer.json 的推理变体名（自动取源运行与开关）。返回 eval 态 CPU 模型。"""
    d = ROOT / "runs" / run
    if (d / "meta_infer.json").exists() and not (d / "best.ckpt").exists():
        mi = json.loads((d / "meta_infer.json").read_text())
        return load_run_model(mi["source_run"], list(mi["toggles"]) + list(toggles))
    meta = json.loads((d / "meta.json").read_text())
    model = build_model(meta["model"], in_ch=N_CH, **meta["kw"])
    ck = torch.load(d / "best.ckpt", map_location="cpu", weights_only=True)
    model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=True)
    return apply_toggles(model, toggles).eval()
