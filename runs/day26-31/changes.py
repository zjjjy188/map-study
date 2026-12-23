"""独立重算 QA 结果并导出预测由错转对及由对转错的题号。"""
import csv
from pathlib import Path
from collections import Counter
import json
import re

here = Path(__file__).resolve().parent
queries = json.loads((here.parents[1]/".venv/questions.json").read_text(encoding="utf8"))
def norm(s):
    return re.findall("[a-z0-9]+",s.lower())

def answers(model):
    rows = list(csv.DictReader((here/f"qa_{model}.csv").open(encoding="utf8")))
    assert len(rows)==1000
    for q,r in zip(queries*2,rows):
        assert q["row"]==int(r["row"]) and q["split"]==r["split"]
        assert q[r["condition"]]==r["image"]
        a,b = norm(q["label"]),norm(r["text"])
        assert int(r["em"])==int(a==b)
        hits=sum(min(a.count(k),b.count(k)) for k in set(a))
        assert abs(float(r["f1"])-2*hits/(len(a)+len(b)))<1e-8
    return rows[:500]
a,b=answers("base"),answers("lora")
counts=Counter()
with (here/"qa_changes.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.writer(f)
    writer.writerow(["split","row","image","overlap","category","base","lora","delta"])
    for q,r,s in zip(queries,a,b):
        delta=int(s["em"])-int(r["em"])
        counts[delta]+=1
        if delta:
            writer.writerow([q["split"],q["row"],q["image"],q["overlap"],q["category"],r["text"],s["text"],delta])
print(counts)
