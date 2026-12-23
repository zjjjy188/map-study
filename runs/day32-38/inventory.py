"""按文件及 RGB 像素精确去重，Country 独立于 Day31 的清单。"""
from pathlib import Path
import hashlib
import csv
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "MapReader"
DATA = ROOT / "data"

def hashes(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        pixels = str(rgb.size).encode()+rgb.tobytes()
    return hashlib.sha256(path.read_bytes()).hexdigest(), hashlib.sha256(pixels).hexdigest()

def save(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(name):
    with (HERE/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def main():
    groups={"train":list((DATA/"MapTrain/Map_samples").glob("*.jpg")),
            "db":list((DATA/"MapEval-DB").glob("*/Map/*.jpg")),
            "qa":list((DATA/"MapEval-QA").glob("*/Map/*.jpg"))}
    indexed={k:[hashes(p) for p in v] for k,v in groups.items()}
    print({k:len(v) for k,v in indexed.items()})
    seen=set()
    result=[]
    for p in sorted((DATA/"MapEval-DB/Country").glob("*/Map/*.jpg")):
        file_id, pixel_id = hashes(p)
        with Image.open(p) as im:
            assert im.size==(256,256)
        row=dict(region=p.parents[1].name,image=p.relative_to(ROOT).as_posix(),
                 file_sha256=file_id,rgb_sha256=pixel_id)
        for k,group in indexed.items():
            row[k+"_file"]=int(any(file_id==a for a,b in group))
            row[k+"_rgb"]=int(any(pixel_id==b for a,b in group))
        row["duplicate"]=int(pixel_id in seen)
        row["day15"]=int(row["region"]=="China" and p.name=="12_16.jpg")
        row["eligible"]=int(not any(list(row.values())[4:]))
        seen.add(pixel_id)
        result.append(row)
    assert len(result)==30
    save("inventory.csv",result)
    print({k:sum(r[k] for r in result) for k in list(result[0])[4:]})

if __name__=="__main__":
    main()
