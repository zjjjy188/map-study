"""从仓库直接验收，不依赖 GPU、外部模型、Java 和原图。"""
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from statistics import mean

here = Path(__file__).resolve().parent
def rows(name):
    with (here/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

db = json.loads((here.parent/"mapeval-db/manifest.json").read_text(encoding="utf-8-sig"))
images = {r["image"] for r in db["items"]}
assert len(images)==250
meta = json.loads((here/"train.json").read_text())
assert hashlib.sha256((here/"adapter.safetensors").read_bytes()).hexdigest()==meta["adapter_sha256"]
training_bytes=(here.parents[1]/"transfer/MapTrain_captions_check.csv").read_bytes()
# 记录的原始摘要对应 Windows 检出时的 CRLF。
assert hashlib.sha256(training_bytes.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()==meta["data_sha256"]
train=rows("train")
assert len(train)==25 and len(set(" ".join(r["images"] for r in train).split()))==200
assert len(rows("vision"))==10
for mode in ["base","lora"]:
    first=rows("first_"+mode)
    assert len(first)==500 and {(r["image"],r["dot"]) for r in first}=={(i,d) for i in images for d in "01"}
    assert all(r["top"]=="378" for r in first)
    captions=rows("captions_"+mode)
    assert len(captions)==270 and len(rows("repeat_"+mode))==10
    plain = [r for r in captions if r["setting"]=="A"]
    assert {r["image"] for r in plain}==images and len(plain)==250
    assert all(r["text"] and int(r["tokens"])<=256 for r in captions)
    scores=rows("scores_"+mode)
    assert [int(r["n"]) for r in scores]==[250,247,200,50,10,10,10]
    assert all(math.isfinite(float(r[key])) for r in scores for key in ["BLEU1","BLEU2","BLEU3","BLEU4","METEOR","CIDEr"])
    assert int(scores[0]["hit_limit"])==sum(r["stopped"]=="0" for r in plain)
    qa = rows("qa_"+mode)
    assert len(qa)==len({(r["split"],r["row"],r["condition"]) for r in qa})==1000
    full = [r for r in qa if r["condition"]=="image"]
    assert len(full)==500 and len({r["image"] for r in full})==70
    for r in rows("qa_summary"):
        if r["model"]!=mode:
            continue
        subset = [q for q in full if r["subset"] in ("all",q["category"],q["split"])
                  or (r["subset"]=="clean" and q["overlap"]=="0")]
        assert len(subset)==int(r["n"]) and sum(int(q["em"]) for q in subset)==int(r["em"])
        assert math.isclose(mean(float(q["f1"]) for q in subset),float(r["f1"]))
assert Counter(r["delta"] for r in rows("qa_changes"))=={"1":13,"-1":3}
assert len(rows("prompt_details"))==80
for stem in ("retrieval","retrieval_windows"):
    detail=rows(stem)
    for r in rows(stem+"_summary"):
        subset=[x for x in detail if (x["pool"],x["direction"])==(r["pool"],r["direction"])]
        assert len(subset)==int(r["n"])
        for n in (1,5,10):
            assert sum(int(x["rank"])<=n for x in subset)==int(r[f"top{n}"])
nav=rows("navigation")
assert len(nav)==4 and all(r["connected"]=="1" and r["broken_connected"]=="0" for r in nav)
print("通过：训练 200 图，首词 1000 次，描述 560 条，问答 2000 条，检索与导航对照。")
