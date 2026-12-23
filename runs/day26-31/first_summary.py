"""复核两种模型及两种标点的配对首词分差。"""
from pathlib import Path
from statistics import mean, median
import csv
import json
import math

HERE = Path(__file__).resolve().parent
data = json.loads((HERE.parent/"mapeval-db/manifest.json").read_text(encoding="utf-8-sig"))
info = {}
for mode in ("base","lora"):
    with (HERE/f"first_{mode}.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows)==500
    for r in rows:
        v = float(r["margin"])
        assert math.isclose(v,float(r["the"])-float(r["eos"]))
        assert abs(v-math.log(float(r["p_the"])/float(r["p_eos"])))<1e-4
        info[mode,int(r["dot"]),r["image"]] = r

summary = []
for clean in [False,True]:
    images = [i["image"] for i in data["items"] if not clean or i["image"] not in data["training_overlap_sha256"]]
    for mode in ("base","lora"):
        for dot in (1,0):
            subset = [info[mode,dot,i] for i in images]
            margins = [float(r["margin"]) for r in subset]
            summary.append(dict(dataset="clean" if clean else "all",model=mode,dot=dot,n=len(images),
                                the=sum(r["top"]=="378" for r in subset),
                                eos=sum(r["top"]=="49279" for r in subset),
                                mean_the=mean(float(r["p_the"]) for r in subset),
                                mean_margin=mean(margins),median_margin=median(margins),
                                top_changed_no_dot=sum(info[mode,1,i]["top"]!=info[mode,0,i]["top"] for i in images),
                                lora_margin_increased=sum(float(info["lora",dot,i]["margin"])>
                                                          float(info["base",dot,i]["margin"]) for i in images)))
with (HERE/"first_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
