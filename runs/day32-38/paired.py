"""逐图配对。平分单列，不按选项顺序强行打破平局。"""
import sys
from collections import defaultdict
from statistics import mean
from inventory import read, save

def summarize(task,models):
    data=[]
    per_map=[]
    reference=read("pairs.csv" if task=="direction" else "membership.csv")
    keys={(r["image"],r["reverse"],r["swap"]):r["answer"] for r in reference}
    assert len(keys)==108
    for model in models:
        raw=read(f"{task}_{model}.csv")
        assert len(raw)==324
        for condition in ("original","mismatch","mean"):
            subset=[r for r in raw if r["condition"]==condition]
            assert len(subset)==108 and {(r["image"],r["pair"],r["swap"]):r["answer"] for r in subset}==keys
            paired=defaultdict(list)
            votes=[]
            for r in subset:
                margin=float(r["a"])-float(r["b"])
                votes.append("A" if margin>0 else "B" if margin<0 else "tie")
                paired[r["image"],r["pair"]].append(margin if r["answer"]=="A" else -margin)
            assert len(paired)==54 and all(len(a)==2 for a in paired.values())
            maps=sorted({key[0] for key in paired})
            for image in maps:
                m0,m1=[mean(paired[image,str(j)]) for j in (0,1)]
                per_map.append(dict(model=model,condition=condition,image=image,
                                    first_margin=m0,second_margin=m1,both=int(min(m0,m1)>0)))
            data.append(dict(model=model,condition=condition,n=108,
                             free_top_other=sum(r["top_ab"]=="other" for r in subset),
                             forced_A=votes.count("A"),forced_B=votes.count("B"),tied=votes.count("tie"),
                             correct=sum(v==r["answer"] for v,r in zip(votes,subset)),
                             stable_after_swap=sum(a*b>0 for a,b in paired.values()),
                             paired_correct=sum(mean(v)>0 for v in paired.values()),
                             paired_tie=sum(mean(v)==0 for v in paired.values()),
                             both_correct=sum(r["both"] for r in per_map[-27:])))
    save(task+"_by_map.csv",per_map)
    save(task+"_summary.csv",data)
    print(task,data[0])

if __name__=="__main__":
    summarize(sys.argv[1],sys.argv[2:])
