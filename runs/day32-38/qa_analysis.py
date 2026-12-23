"""严格以原工作表行号配对，不把训练种子视为独立样本。"""
from inventory import HERE,read,save
from statistics import mean
import random
from collections import defaultdict

old=HERE.parent/"day26-31"
data={}
for model,source in [("base",old/"qa_base.csv"),("2023",old/"qa_lora.csv"),
                     ("2024","2024/qa_lora.csv"),("2025","2025/qa_lora.csv")]:
    rows=read(source)
    data[model]={(r["split"],r["row"],r["condition"]):r for r in rows}
    assert len(rows)==len(data[model])==1000
base=data["base"]
for table in data.values():
    assert table.keys()==base.keys()
    for k,r in table.items():
        assert all(r[t]==base[k][t] for t in ("image","category","overlap"))
keys=[k for k in base if k[2]=="image"]
assert len(keys)==500
summary=[]
changes=[]
for subset in ["all","clean","Urban","Rural","1","2","3","4"]:
    chosen=[k for k in keys if subset in ("all",k[0],base[k]["category"]) or
            (subset=="clean" and base[k]["overlap"]=="0")]
    for model,table in data.items():
        diffs=[int(table[k]["em"])-int(base[k]["em"]) for k in chosen]
        summary.append(dict(subset=subset,model=model,n=len(chosen),
            em=sum(int(table[k]["em"]) for k in chosen),
            f1=mean(float(table[k]["f1"]) for k in chosen),
            wrong_em=sum(int(table[k[:2]+("mismatch",)]["em"]) for k in chosen),
            gain=diffs.count(1),loss=diffs.count(-1)))
for k in keys:
    r=base[k]
    changes.append(dict(split=r["split"],row=r["row"],image=r["image"],category=r["category"],
        overlap=r["overlap"],**{"em_"+s:t[k]["em"] for s,t in data.items()},
        seeds_correct=sum(int(data[s][k]["em"]) for s in ("2023","2024","2025"))))
bands=[]
for subset in ["all","clean","2"]:
    for metric in ["em","f1"]:
        groups=defaultdict(list)
        for k in keys:
            r=base[k]
            if subset=="clean" and r["overlap"]!="0" or subset=="2" and r["category"]!="2":
                continue
            delta=mean(float(data[s][k][metric]) for s in ("2023","2024","2025"))-float(r[metric])
            groups[r["image"]].append(delta)
        pairs=[(sum(g),len(g)) for g in groups.values()]
        def pooled(p):
            return sum(x for x,n in p)/sum(n for x,n in p)
        rng=random.Random(2023)
        boot=sorted(pooled(rng.choices(pairs,k=len(pairs))) for _ in range(5000))
        bands.append(dict(subset=subset,metric=metric,images=len(groups),n=sum(n for x,n in pairs),
                          delta=pooled(pairs),lo=boot[124],hi=boot[4874]))
save("qa_results.csv",summary)
save("qa_stability.csv",changes)
save("qa_bootstrap.csv",bands)
