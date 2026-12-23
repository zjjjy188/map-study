"""本地 SmolVLM 对照，路径均相对本脚本，模型目录由 SMOL_DIR 指定。"""
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, AutoModelForImageTextToText

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MODEL = Path(os.getenv("SMOL_DIR", "D:/AI-models/SmolVLM-500M-Instruct"))
DB = json.loads((ROOT / "runs/mapeval-db/manifest.json").read_text(encoding="utf-8-sig"))
PROMPT = DB["prompt"]
PILOT = json.loads((ROOT / "runs/mapeval-db/pilot-10.json").read_text(encoding="utf-8-sig"))["items"]
DT = torch.bfloat16


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def chunks(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i:i+n]


def setup():
    torch.manual_seed(2023)
    torch.set_num_threads(4)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.size = {"longest_edge": 512}
    proc.tokenizer.padding_side = "left"
    m = AutoModelForImageTextToText.from_pretrained(
        MODEL, local_files_only=True, dtype=DT, attn_implementation="sdpa"
    ).cuda().eval().requires_grad_(False)
    assert proc.tokenizer.eos_token_id == m.generation_config.eos_token_id == 49279
    return m, proc


def inputs(proc, rows, prefix=""):
    msgs, images = [], []
    for row in rows:
        content = [{"type": "image"}, {"type": "text", "text": row.get("prompt", PROMPT)}]
        msgs.append(proc.apply_chat_template([dict(role="user", content=content)],
                    add_generation_prompt=True) + prefix)
        with Image.open(ROOT / "MapReader" / row["image"]) as im:
            images.append([im.convert("RGB")])
    return proc(text=msgs, images=images, padding=True, return_tensors="pt").to("cuda", dtype=DT)


class Delta(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 8, bias=False, device="cuda")
        self.b = nn.Linear(8, base.out_features, bias=False, device="cuda")
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + (2 * self.b(self.a(x.float()))).to(x.dtype)


def attach(m, restore=False):
    for block in m.model.text_model.layers:
        for key in ("q_proj", "v_proj"):
            attn = block.self_attn
            setattr(attn, key, Delta(getattr(attn, key)))
    params = {k: v for k, v in m.named_parameters() if v.requires_grad}
    if restore:
        from safetensors.torch import load_file
        state = load_file(str(OUT / "adapter.safetensors"))
        assert set(state) == set(params)
        with torch.no_grad():
            for key, v in params.items():
                v.copy_(state[key])
                assert torch.equal(v.cpu(), state[key])
    return params
