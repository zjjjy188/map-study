"""每图只计一次。错图列只衡量与原图答案的一致性。"""
from inventory import read, save

details, summary = [], []
for model in ("base", "2023", "2024", "2025"):
    data = read(f"local_{model}.csv")
    direct = {r["image"]: r for r in read(f"words_{model}.csv")
              if r["task"] == "direction" and r["pair"] == r["swap"] == "0"
              and r["matched"] == "1"}
    rows = []
    for a in read("anchors.csv"):
        path = f'data/MapEval-DB/Country/{a["region"]}/Map/{a["file"]}'
        part = [r for r in data if r["image"] == path]
        assert len(part) == 4 and len({r["axis"] for r in part}) == 1
        axis = part[0]["axis"]
        early, late = ("left","right") if axis == "x" else ("above","below")
        truth = early if int(a[axis+"1"]) < int(a[axis+"2"]) else late
        assert direct[path]["answer"] == truth
        row = dict(model=model, image=path, first=a["first"], second=a["second"],
                   axis=axis, truth=truth, direct=direct[path]["predicted"])
        for key in ("original","control"):
            pair = [r for r in part if (r["shown"] == path) == (key == "original")]
            assert len({r["shown"] for r in pair}) == 1
            d = {r["pair"]:float(r["delta"]) for r in pair}
            score = d["0"] - d["1"]
            row[key+"_score"] = score
            row[key] = early if score > 0 else late if score < 0 else "tie"
        rows.append(row)
    assert len(rows) == len(direct) == 27
    details.extend(rows)
    for axis in ("all","x","y"):
        group = [r for r in rows if axis in ("all",r["axis"])]
        def count(k):
            return sum(r[k] == r["truth"] for r in group)
        summary.append(dict(model=model,axis=axis,n=len(group),direct=count("direct"),
                            original=count("original"),control_agreement=count("control"),
                            ties=sum(r["original"]=="tie" for r in group)))
save("local_detail.csv",details)
save("local_summary.csv",summary)
