"""消除字母选项，按同一问题的不同图像记录候选词和无约束最高分词。"""
import sys
import json
from pathlib import Path
import torch
from inventory import read,save,HERE
from pairs import make
sys.path.insert(0,str(HERE.parent/"day26-31"))
import common

def build():
    q = make()
    rows=[]
    for i,r in enumerate(read("anchors.csv")):
        image=q[4*i]["image"]
        assert image.endswith("/"+r["file"])
        region=[a for a in read("anchors.csv") if a["region"]==r["region"]]
        distractor=region[(region.index(r)+len(region)//2)%len(region)]
        other=image.rsplit("/",1)[0]+"/"+distractor["file"]
        for rev in (0,1):
            a,b=(r["second"],r["first"]) if rev else (r["first"],r["second"])
            assert a not in (distractor["first"],distractor["second"])
            for present,im in [(1,image),(0,other)]:
                rows.append(dict(task="label",image=image,shown=im,pair=rev,swap=0,
                    prompt=f'Does this map show the label "{a}"? Answer yes or no.',
                    first="yes",second="no",answer="yes" if present else "no"))
            for swap in (0,1):
                ref=q[4*i+2*rev+swap]
                choices=["left","right"] if ref["axis"]=="x" else ["above","below"]
                opt=choices[::-1] if swap else choices
                question=(f'Compare the map labels "{a}" and "{b}". Where is "{a}" relative to "{b}"? '
                          f'Reply with one word: {opt[0]} or {opt[1]}.')
                for im in (image,other):
                    rows.append(dict(task="direction",image=image,shown=im,pair=rev,swap=swap,
                        prompt=question,first=choices[0],second=choices[1],
                        answer=opt["AB".index(ref["answer"])] if im==image else "NA"))
    return rows

@torch.inference_mode()
def probe(m,p,name):
    qs=build()
    save("word_questions.csv",qs)
    result=[]
    def tokens(word):
        variants=[p.tokenizer.encode(" "+w,add_special_tokens=False) for w in [word,word.title()]]
        assert all(len(ids)==1 for ids in variants)
        return [ids[0] for ids in variants]
    for batch in common.chunks(qs,12):
        x=common.inputs(p,[dict(image=r["shown"],prompt=r["prompt"]) for r in batch])
        logits=m(**x,use_cache=False).logits[:,-1].float().cpu()
        for r,v in zip(batch,logits):
            def score(w):
                return float(torch.logsumexp(v[tokens(w)],0))
            diff=score(r["first"])-score(r["second"])
            top=p.tokenizer.decode([int(v.argmax())]).strip().lower()
            result.append(dict(task=r["task"],image=r["image"],pair=r["pair"],swap=r["swap"],
                               matched=int(r["image"]==r["shown"]),answer=r["answer"],
                               predicted=r["first"] if diff>0 else r["second"] if diff<0 else "tie",
                               margin=diff,top_token=top))
    assert len(result)==324
    save("words_"+name+".csv",result)
    print(name,len(result),flush=True)

if __name__=="__main__":
    m,p=common.setup()
    probe(m,p,"base")
    common.attach(m)
    m.eval()
    from safetensors.torch import load_file
    params={k:v for k,v in m.named_parameters() if v.requires_grad}
    for seed in ["2023","2024","2025"]:
        folder=HERE.parent/"day26-31" if seed=="2023" else HERE/seed
        weights=folder/"adapter.safetensors"
        assert common.digest(weights)==json.loads((folder/"train.json").read_text())["adapter_sha256"]
        state=load_file(str(weights))
        assert params.keys()==state.keys()
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(state[k])
                assert torch.equal(v.cpu(),state[k])
        probe(m,p,seed)
