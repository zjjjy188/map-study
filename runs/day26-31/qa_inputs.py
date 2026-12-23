"""从公开工作表读取有效行。中间文件仅在本地使用。"""
from pathlib import Path
import json
import hashlib
import openpyxl

root = Path(__file__).resolve().parents[2]
data = root/"MapReader/data"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

trained = {sha(p) for p in (data/"MapTrain/Map_samples").glob("*.jpg")}
rows = []
for split, count in [("Urban",400),("Rural",100)]:
    path = data/"MapEval-QA"/split
    sheet = openpyxl.load_workbook(path/("MapEvalQA_"+split+".xlsx"),read_only=True).active
    valid = [(k,r) for k,r in enumerate(sheet.values,1) if k>1 and any(r)]
    assert len(valid)==count
    files = sorted({r[0] for k,r in valid})
    for k,(name,q,ref,category) in valid:
        assert all([name,q,ref,category])
        other = files[(files.index(name)+1)%len(files)]
        assert sha(path/"Map"/name)!=sha(path/"Map"/other)
        rows.append(dict(split=split,row=k,category=category,
                         image="data/MapEval-QA/"+split+"/Map/"+name,
                         mismatch="data/MapEval-QA/"+split+"/Map/"+other,
                         overlap=int(sha(path/"Map"/name) in trained),
                         prompt=str(q).strip()+" Answer briefly.",label=str(ref)))
(root/".venv").mkdir(exist_ok=True)
(root/".venv/questions.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
print(len(rows),sum(r["overlap"] for r in rows))
