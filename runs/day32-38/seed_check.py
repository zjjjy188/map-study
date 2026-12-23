"""训练日志覆盖校验与增量参数比较。直接比较 B@A 更新，不比较两因子的坐标系。"""
from inventory import HERE, read, save
from itertools import combinations
from statistics import mean
from safetensors.torch import load_file
from pathlib import Path
import torch
import json
import hashlib

torch.set_num_threads(4)
runs={}
stats=[]
for seed in ["2023","2024","2025"]:
    folder=HERE.parent/"day26-31" if seed=="2023" else HERE/seed
    log=read(folder/"train.csv")
    meta=json.loads((folder/"train.json").read_text())
    weights=folder/"adapter.safetensors"
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==meta["adapter_sha256"]
    state=load_file(str(weights))
    assert all(torch.isfinite(v).all() for v in state.values())
    assert len(state)==128 and sum(v.numel() for v in state.values())==819200
    assert meta["seed"]==int(seed) and meta["rank"]==8 and meta["alpha"]==16
    samples=[img for row in log for img in row["images"].split()]
    assert len(set(samples))==len(samples)==200 and len(log)==25
    stats.append(dict(seed=seed,n=len(samples),updates=len(log),tokens=sum(int(r["tokens"]) for r in log),
                      first5=mean(float(r["loss"]) for r in log[:5]),
                      last5=mean(float(r["loss"]) for r in log[-5:]),
                      loss=mean(float(r["loss"]) for r in log)))
    runs[seed]=(samples,state)
save("training.csv",stats)
pairs=[]
for left,right in combinations(runs,2):
    images,x=runs[left]
    other,y=runs[right]
    assert set(images)==set(other) and x.keys()==y.keys()
    dot=nx=ny=0.
    for key in sorted(x):
        if not key.endswith(".a.weight"):
            continue
        def update(s):
            return 2*(s[key.replace(".a.weight",".b.weight")] @ s[key])
        a,b=update(x),update(y)
        dot+=float((a*b).sum())
        nx+=float((a*a).sum())
        ny+=float((b*b).sum())
    pairs.append(dict(left=left,right=right,same_position=sum(a==b for a,b in zip(images,other)),
                      norm_left=nx**.5,norm_right=ny**.5,update_cosine=dot/(nx*ny)**.5))
save("updates.csv",pairs)
print(stats,pairs)
