"""仅复核作者公开的四条路径日志，不运行其 pkl 或推理程序。"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from hashlib import sha1

def continuous(edges,start,end):
    return (edges[0][0]==start and edges[-1][-1]==end
            and all(a[1]==b[0] for a,b in zip(edges,edges[1:])))

data = Path(sys.argv[1]).read_bytes().replace(b"\r\n",b"\n")
blob = sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
assert blob=="d5a3d1e8e1cf265d16799a2013d46c2fb4f89774"
table=[]
for n,raw in enumerate(data.splitlines(),1):
    row = json.loads(raw)
    edges = [re.sub(r"^\d+\.\s*","",v).split(" (")[0].split(" -> ") for v in row["answer"]]
    assert len(edges)==2 and all(len(e)==2 for e in edges)
    broken = [edges[0],["__wrong_start__",edges[1][1]]]
    table.append(dict(line=n,map_id=row["image_id"],reported_success=row["success"],
                      path_score=row["path_score"],connected=int(continuous(edges,row["start"],row["destination"])),
                      broken_connected=int(continuous(broken,row["start"],row["destination"]))))
with Path(__file__).with_name("navigation.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
print(statistics.mean(r["path_score"] for r in table))
