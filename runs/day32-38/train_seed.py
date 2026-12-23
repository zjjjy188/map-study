"""单轮本地训练。固定顺序种子，图像侧冻结。"""
import csv
import json
import random
import torch
from safetensors.torch import save_file
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"day26-31"))
import common
from common import ROOT, MODEL, attach, chunks, digest, inputs, save, setup

seed = int(sys.argv[1])
assert seed in (2024, 2025)
OUT = Path(__file__).resolve().parent / str(seed)
OUT.mkdir(exist_ok=True)
common.OUT = OUT
m, proc = setup()
torch.manual_seed(seed)
params = attach(m)
m.train()
opt = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.01)
source = ROOT / "transfer/MapTrain_captions_check.csv"
with source.open(encoding="utf-8-sig") as f:
    rows = [dict(image="data/MapTrain/Map_samples/"+r["Map"], caption=r["Map description"].strip())
            for r in csv.DictReader(f)]
assert len(rows)==len({r["image"] for r in rows})==200
random.Random(seed).shuffle(rows)
logs = []
for step, batch in enumerate(chunks(rows, 8), 1):
    opt.zero_grad(set_to_none=True)
    losses, lengths = [], []
    for mini in chunks(batch, 2):
        x = inputs(proc, mini)
        answer = proc.tokenizer([" "+r["caption"]+proc.tokenizer.eos_token for r in mini],
                                add_special_tokens=False)["input_ids"]
        assert all(a[0]==378 and a[-1]==49279 for a in answer)
        lengths.extend(map(len,answer))
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a in answer],
                                             batch_first=True, padding_value=-100).cuda()
        labels = torch.cat([torch.full_like(x.input_ids,-100), ids],dim=1)
        x["input_ids"] = torch.cat([x.input_ids, ids.masked_fill(ids==-100,2)],dim=1)
        x["attention_mask"] = torch.cat([x.attention_mask, (ids!=-100).long()],dim=1)
        loss = m(**x, labels=labels, use_cache=False).loss
        assert torch.isfinite(loss)
        (loss / 4).backward()
        losses.append(float(loss.detach()))
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    opt.step()
    logs.append(dict(step=step,loss=sum(losses)/4,norm=float(norm),tokens=sum(lengths),
                     images=" ".join(r["image"].split("/")[-1] for r in batch)))
    print(step, logs[-1]["loss"], flush=True)
save("train.csv",logs)
weights = OUT/"adapter.safetensors"
save_file({k:v.detach().cpu() for k,v in params.items()},str(weights))
meta = dict(model=MODEL.name, model_sha256=digest(MODEL/"model.safetensors"),
            data_sha256=digest(source), adapter_sha256=digest(weights),layers=len(m.model.text_model.layers),
            trainable=sum(v.numel() for v in params.values()), tensors=len(params),
            gpu=torch.cuda.get_device_name(0),max_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            torch=str(torch.__version__), seed=seed, rank=8, alpha=16, lr=1e-4,
            global_batch=8, micro_batch=2, source="MapTrain",steps=len(logs))
(OUT/"train.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
print(meta)
