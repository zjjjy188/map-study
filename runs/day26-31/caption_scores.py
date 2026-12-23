"""按各自候选集重算文本指标，原始计分乘 100。"""
import sys
import csv
import json
import statistics as stats
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"report"))
from score import tokenize, score, read

def repetition(text):
    tokens = text.split()
    grams = list(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))
    return 1-len(set(grams))/len(grams) if grams else 0

def run(mode):
    db = read("manifest.json")
    refs = {r["image"]:r for r in db["items"]}
    pilot = {r["image"] for r in read("pilot-10.json")["items"]}
    rows = list(csv.DictReader((here/f"captions_{mode}.csv").open(encoding="utf8")))
    expected = {("A",i) for i in refs}|{(s,i) for s in "BC" for i in pilot}
    assert len(rows)==270 and {(r["setting"],r["image"]) for r in rows}==expected
    assert all(r["text"].strip() and refs[r["image"]]["split"]==r["split"] for r in rows)
    toks = tokenize([refs[r["image"]]["reference"] for r in rows]+[r["text"] for r in rows])
    assert len(toks)==540 and all(toks)
    for j,r in enumerate(rows):
        r.update(ref=toks[j],hyp=toks[j+270])
    out = []
    for group,s in [("all","A"),("clean","A"),("Urban","A"),("Rural","A"),
                    ("pilot","A"),("pilot","B"),("pilot","C")]:
        samples = [r for r in rows if r["setting"]==s and (group=="all" or
                   (group=="clean" and r["image"] not in db["training_overlap_sha256"]) or
                   r["split"]==group or (group=="pilot" and r["image"] in pilot))]
        metrics = score([r["ref"] for r in samples],[r["hyp"] for r in samples])
        result = dict(model=mode,subset=group,prompt=s,n=len(samples),
                      hit_limit=sum(r["stopped"]=="0" for r in samples),
                      avg_tokens=stats.mean(int(r["tokens"]) for r in samples),
                      avg_words=stats.mean(len(r["hyp"].split()) for r in samples),
                      repeat4=stats.mean(repetition(r["hyp"]) for r in samples))
        result.update({key:100*float(x) for key,x in zip(["BLEU1","BLEU2","BLEU3","BLEU4","METEOR","CIDEr"],metrics)})
        out.append(result)
        print(mode,group,s,result["METEOR"],flush=True)
    with (here/f"scores_{mode}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
if __name__=="__main__":
    run(sys.argv[1])
