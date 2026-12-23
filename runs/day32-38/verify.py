"""只读核验归档数据。无需显卡或原图。"""
import csv
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
old = here.parent / "day26-31"

def read(name, n):
    with (here / name).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, name
    return rows

if not __debug__:
    raise RuntimeError("请关闭优化模式以启用断言")
read("inventory.csv",30)
read("anchors.csv",27)
read("pairs.csv",108)
read("qa_stability.csv",500)
for model, expected in zip(("base","2023","2024","2025"), (158,168,168,166)):
    folder = old if model in ("base","2023") else here/model
    if model != "base":
        meta = json.loads((folder/"train.json").read_text(encoding="utf8"))
        digest = hashlib.sha256((folder/"adapter.safetensors").read_bytes()).hexdigest()
        assert meta["seed"] == int(model) and meta["adapter_sha256"] == digest
    qa = read(folder/("qa_base.csv" if model=="base" else "qa_lora.csv"),1000)
    assert len({(r["split"],r["row"],r["condition"]) for r in qa})==1000
    original = [r for r in qa if r["condition"]=="image"]
    assert len(original)==500 and sum(int(r["em"]) for r in original)==expected
    for task in ("direction","labels"):
        assert all(float(r["b"])>float(r["a"]) for r in read(f"{task}_{model}.csv",324))
    words = read(f"words_{model}.csv",324)
    hits = sum(r["answer"]==r["predicted"] for r in words
               if r["matched"]=="1" and r["task"]=="direction")
    assert hits==sum(int(r["word_hits"]) for r in read("balance.csv",16) if r["model"]==model)
    raw = read(f"local_{model}.csv",108)
    delta = {(r["image"],r["pair"]):float(r["early"])-float(r["late"])
             for r in raw if r["image"]==r["shown"]}
    maps = [r for r in read("local_detail.csv",108) if r["model"]==model]
    assert len(delta)==54 and len(maps)==27
    for r in maps:
        score = delta[r["image"],"0"]-delta[r["image"],"1"]
        assert score==float(r["original_score"])
        assert score and (score>0)==(r["original"] in ("left","above"))
    assert sum(r["original"]==r["truth"] for r in maps)==26
    print(model,expected,hits,26)
print("归档核验通过")
