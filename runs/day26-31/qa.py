"""以相同问题对比原图和同分组的另一张图。"""
from collections import Counter
import json
import re
import torch
from common import ROOT, setup, attach, inputs, chunks, save

def words(s):
    return re.findall("[a-z0-9]+",s.lower())

def compare(text,ref):
    a,b = words(text),words(ref)
    assert b
    hits = sum((Counter(a)&Counter(b)).values())
    return int(a==b), 2*hits/(len(a)+len(b))

@torch.inference_mode()
def run(m,p,mode):
    rows = json.loads((ROOT/".venv/questions.json").read_text(encoding="utf8"))
    result = []
    for field in ["image","mismatch"]:
        for group in chunks(rows,25):
            x = inputs(p,[dict(image=r[field],prompt=r["prompt"]) for r in group])
            y = m.generate(**x, max_new_tokens=32, do_sample=False, num_beams=1)
            for row, ids in zip(group,y[:,x.input_ids.size(1):].tolist()):
                text = p.tokenizer.decode(ids,skip_special_tokens=True).strip()
                em,f1 = compare(text,row["label"])
                result.append(dict(split=row["split"],row=row["row"],category=row["category"],
                                   overlap=row["overlap"],condition=field,image=row[field],
                                   text=text,em=em,f1=f1,stopped=int(49279 in ids)))
            if len(result)%100==0:
                print(mode,len(result),flush=True)
    save("qa_"+mode+".csv",result)

if __name__=="__main__":
    m,p = setup()
    run(m,p,"base")
    attach(m,restore=True)
    m.eval()
    run(m,p,"lora")
