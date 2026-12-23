"""同一对标注换参照方向或换候选顺序，统计单题和成对表现。"""
from inventory import read, save
from statistics import mean

out=[]
detail=[]
for seed in ["base","2023","2024","2025"]:
    rows=read("words_"+seed+".csv")
    assert len(rows)==324
    labels=[r for r in rows if r["task"]=="label"]
    directions=[r for r in rows if r["task"]=="direction"]
    assert len(labels)==108 and len(directions)==216
    def index(rs):
        ans={(r["image"],r["pair"],r["swap"],r["matched"]):r for r in rs}
        assert len(ans)==len(rs)
        return ans
    lut=index(labels)
    d=index(directions)
    maps=sorted({k[0] for k in d})
    assert len(maps)==27
    for image in maps:
        for rev in ("0","1"):
            a,b=[lut[image,rev,"0",match] for match in ("1","0")]
            orig=[d[image,rev,swap,"1"] for swap in ("0","1")]
            wrong=[d[image,rev,swap,"0"] for swap in ("0","1")]
            assert a["answer"]=="yes" and b["answer"]=="no"
            assert orig[0]["answer"]==orig[1]["answer"]
            detail.append(dict(model=seed,image=image,pair=rev,
                pos=int(a["predicted"]=="yes"),neg=int(b["predicted"]=="no"),
                label_margin_gain=float(a["margin"])-float(b["margin"]),
                direct_correct=sum(r["predicted"]==r["answer"] for r in orig),
                stable=int(orig[0]["predicted"]==orig[1]["predicted"]!="tie"),
                unchanged=sum(x["predicted"]==y["predicted"] for x,y in zip(orig,wrong))))
    pairs=detail[-54:]
    orig=[r for r in directions if r["matched"]=="1"]
    out.append(dict(model=seed,positive=sum(r["pos"] for r in pairs),
        negative=sum(r["neg"] for r in pairs),both=sum(r["pos"]*r["neg"] for r in pairs),
        yes_gain_positive=sum(r["label_margin_gain"]>0 for r in pairs),
        direction_hits=sum(r["direct_correct"] for r in pairs),
        stable=sum(r["stable"] for r in pairs),both_orders_correct=sum(r["direct_correct"]==2 for r in pairs),
        same_on_wrong=sum(r["unchanged"] for r in pairs),
        label_free_correct=sum(r["top_token"]==r["answer"] for r in labels),
        direction_free_correct=sum(r["top_token"]==r["answer"] for r in orig),
        direction_ties=sum(r["predicted"]=="tie" for r in orig)))
save("word_detail.csv",detail)
save("word_summary.csv",out)
