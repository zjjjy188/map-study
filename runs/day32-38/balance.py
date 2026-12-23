"""均衡选项和指代顺序，分区法仅把同一分数按问法换向。"""
from inventory import read, save

rows = []
opposite = dict(left="right",right="left",above="below",below="above",tie="tie")
for model in ("base","2023","2024","2025"):
    idx = {r["image"]:r for r in read("local_detail.csv") if r["model"]==model}
    bank = [r for r in read(f"words_{model}.csv")
            if r["task"]=="direction" and r["matched"]=="1"]
    for pair in ("0","1"):
        for swap in ("0","1"):
            qs = [r for r in bank if r["pair"]==pair and r["swap"]==swap]
            assert len({r["image"] for r in qs})==len(qs)==27
            def orient(v):
                return opposite[v] if pair=="1" else v
            assert all(orient(idx[r["image"]]["truth"])==r["answer"] for r in qs)
            rows.append(dict(model=model,pair=pair,swap=swap,n=len(qs),
                left_or_above=sum(r["answer"] in ("left","above") for r in qs),
                word_hits=sum(r["predicted"]==r["answer"] for r in qs),
                derived_hits=sum(orient(idx[r["image"]]["original"])==r["answer"] for r in qs)))
save("balance.csv",rows)
