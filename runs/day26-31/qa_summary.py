"""按题号严格配对，按图像聚类重采样；区间不覆盖训练种子和提示变化。"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import random
import statistics as stats

here = Path(__file__).resolve().parent
table = {}
for mode in ["base","lora"]:
    with (here/f"qa_{mode}.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==1000
    for r in rows:
        key = (mode,r["condition"],r["split"],r["row"])
        assert key not in table
        table[key]=r

keys = [(s,i) for m,c,s,i in table if m=="base" and c=="image"]
assert Counter(table[("base","image")+k]["category"] for k in keys)=={"1":191,"2":151,"3":105,"4":53}
def read(mode,c,k):
    return table[(mode,c)+k]

def mean(rows,k):
    return stats.mean(float(r[k]) for r in rows)

for k in keys:
    assert read("base","image",k)["image"]!=read("base","mismatch",k)["image"]
    for c in ["image","mismatch"]:
        assert read("base",c,k)["image"]==read("lora",c,k)["image"]
out = []
bands = []
for subset in ["all","clean","Urban","Rural","1","2","3","4"]:
    selected = []
    for k in keys:
        row=read("base","image",k)
        if subset in ("all",row["split"],row["category"]) or (subset=="clean" and row["overlap"]=="0"):
            selected.append(k)
    for mode in ["base","lora"]:
        correct = [read(mode,"image",k) for k in selected]
        swapped = [read(mode,"mismatch",k) for k in selected]
        out.append(dict(subset=subset,model=mode,n=len(correct),em=sum(int(r["em"]) for r in correct),
                        em_rate=mean(correct,"em"),f1=mean(correct,"f1"),wrong_image_em=mean(swapped,"em"),
                        wrong_image_f1=mean(swapped,"f1"),reached_limit=sum(r["stopped"]=="0" for r in correct),
                        unchanged=sum(a["text"]==b["text"] for a,b in zip(correct,swapped))))
    if subset not in ("all","clean"):
        continue
    clusters = defaultdict(list)
    for k in selected:
        clusters[read("base","image",k)["image"]].append(k)
    for metric in ["em","f1"]:
        pairs = [(sum(float(read("lora","image",k)[metric])-float(read("base","image",k)[metric])
                     for k in group),len(group)) for group in clusters.values()]
        rng = random.Random(2023)
        samples = []
        for _ in range(5000):
            subset_draw = rng.choices(pairs,k=len(pairs))
            samples.append(sum(a for a,b in subset_draw)/sum(b for a,b in subset_draw))
        samples.sort()
        bands.append(dict(subset=subset,metric=metric,maps=len(pairs),questions=len(selected),
                          delta=sum(a for a,b in pairs)/len(selected),lo=samples[124],hi=samples[4874]))
for file,rows in [("qa_summary.csv",out),("qa_intervals.csv",bands)]:
    with (here/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(file,rows[:2])
