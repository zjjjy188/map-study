"""事后探索，保持提示和生成预算不变，禁止重复四元 token 序列。"""
import torch
from common import PILOT, setup, inputs, attach, save

@torch.inference_mode()
def run(m,p,mode):
    x = inputs(p,PILOT)
    seq = m.generate(**x,max_new_tokens=256,do_sample=False,num_beams=1,no_repeat_ngram_size=4)
    rows=[]
    for item,ids in zip(PILOT,seq[:,x.input_ids.shape[1]:].tolist()):
        stop = 49279 in ids
        if stop:
            ids = ids[:ids.index(49279)]
        rows.append(dict(image=item["image"],split=item["split"],setting="D",tokens=len(ids),
                         stopped=int(stop),first=ids[0] if ids else 49279,
                         text=p.tokenizer.decode(ids,skip_special_tokens=True).strip()))
    save("repeat_"+mode+".csv",rows)
    print(mode,sum(r["stopped"] for r in rows),flush=True)

if __name__=="__main__":
    m,p=setup()
    run(m,p,"base")
    attach(m,restore=True)
    m.eval()
    run(m,p,"lora")
