"""十图提示对照。八张城市图有预先选定的对象名或道路编号，另外两张只计生成统计。"""
import csv
import re
import sys
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"report"))
from score import tokenize, read
from caption_scores import repetition

patterns = dict(zip(["16_4007","16_3457","16_4097","15_550","16_5842","16_310","16_1017","14_75"],
                    ["lake concord","thompson (?:rd|road)","little wekiva river","peter cooper village",
                     "423","heather garden","harding park community garden","mott haven"]))
pilot = [r["image"] for r in read("pilot-10.json")["items"]]
details, summary = [],[]
for model in ("base","lora"):
    source=[]
    for kind in ("captions","repeat"):
        with (here/f"{kind}_{model}.csv").open(encoding="utf8") as f:
            source.extend(r for r in csv.DictReader(f) if r["image"] in pilot)
    assert len(source)==40
    texts = tokenize([r["text"] for r in source])
    for r,t in zip(source,texts):
        key = Path(r["image"]).stem
        pat = patterns.get(key)
        hit = "" if pat is None else int(bool(re.search(r"\b"+pat+r"\b",re.sub("[^a-z0-9]+"," ",r["text"].lower()))))
        details.append(dict(model=model,prompt=r["setting"],image=key,tokens=int(r["tokens"]),
                            stopped=int(r["stopped"]),repeat4=repetition(t),target_match=hit))
    for tag in "ABCD":
        group=[r for r in details if r["model"]==model and r["prompt"]==tag]
        assert len(set(r["image"] for r in group))==10
        urban = [r for r in group if r["target_match"]!=""]
        assert len(urban)==8
        summary.append(dict(model=model,prompt=tag,n=len(group),mean_tokens=mean(r["tokens"] for r in group),
                            stopped=sum(r["stopped"] for r in group),repeat4=mean(r["repeat4"] for r in group),
                            urban_matches=sum(r["target_match"] for r in urban),urban_n=len(urban)))
for name,rows in [("prompt_details",details),("prompt_summary",summary)]:
    with (here/f"{name}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
