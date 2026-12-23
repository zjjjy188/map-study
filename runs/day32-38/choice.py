"""读取首位置的候选 A/B 分数。原图、同区错图和均值图使用完全相同的文本。"""
from inventory import HERE,read,save
from pairs import make
import json
import sys
import torch

old = HERE.parent/"day26-31"
sys.path.insert(0,str(old))
import common

def membership():
    anchors=read("anchors.csv")
    questions=[]
    for row in anchors:
        region=row["region"]
        group=[r for r in anchors if r["region"]==region]
        other=group[(group.index(row)+1)%len(group)]
        for idx,field in enumerate(("first","second")):
            for swap in (0,1):
                names=[row[field],other[field]]
                assert names[0]!=names[1]
                if swap:
                    names.reverse()
                q=(f'Which label is visible on the map? A: {names[0]}. '
                   f'B: {names[1]}. Reply with A or B only.')
                questions.append(dict(image=f'data/MapEval-DB/Country/{region}/Map/{row["file"]}',
                                      reverse=idx,swap=swap,prompt=q,answer="AB"[swap]))
    return questions

@torch.inference_mode()
def probe(m,p,model,task,qs):
    ids=[]
    for text in (" A"," B"):
        tid,=p.tokenizer.encode(text,add_special_tokens=False)
        ids.append(tid)
    rows=[]
    images=list(dict.fromkeys(r["image"] for r in qs))
    other={}
    for im in images:
        group=[x for x in images if x.split("/")[-3]==im.split("/")[-3]]
        other[im]=group[(group.index(im)+len(group)//2)%len(group)]
    for batch in common.chunks(qs,12):
        original=common.inputs(p,batch)
        mismatch=common.inputs(p,[dict(image=other[r["image"]],prompt=r["prompt"]) for r in batch])
        assert torch.equal(original.input_ids,mismatch.input_ids)
        for condition,x in (("original",original),("mismatch",mismatch),("mean",original)):
            if condition=="mean":
                pixels=x.pixel_values
                x["pixel_values"]=pixels.mean((-1,-2),keepdim=True).expand_as(pixels).contiguous()
            v=m(**x,use_cache=False).logits[:,-1].float()
            assert torch.isfinite(v).all()
            cand=v[:,ids].cpu().tolist()
            for i,(r,(a,b),top) in enumerate(zip(batch,cand,v.argmax(1).cpu().tolist())):
                rows.append(dict(image=r["image"],condition=condition,
                                 shown=other[r["image"]] if condition=="mismatch" else r["image"],
                                 pair=r["reverse"],swap=r["swap"],answer=r["answer"],
                                 a=a,b=b,top=top,top_ab="AB"[ids.index(top)] if top in ids else "other"))
    assert len(rows)==324
    save(f"{task}_{model}.csv",rows)
    print(task,model,ids,len(rows),flush=True)

if __name__=="__main__":
    m,p=common.setup()
    for name in sys.argv[1:]:
        if name!="base":
            common.OUT=old if name=="2023" else HERE/name
            cfg=json.loads((common.OUT/"train.json").read_text())
            assert cfg["seed"]==int(name)
            assert common.digest(common.OUT/"adapter.safetensors")==cfg["adapter_sha256"]
            if not hasattr(m.model.text_model.layers[0].self_attn.q_proj,"base"):
                common.attach(m,restore=True)
            else:
                from safetensors.torch import load_file
                state=load_file(str(common.OUT/"adapter.safetensors"))
                params={k:v for k,v in m.named_parameters() if v.requires_grad}
                assert params.keys()==state.keys()
                with torch.no_grad():
                    for k,v in params.items():
                        v.copy_(state[k])
                        assert torch.equal(v.cpu(),state[k])
            m.eval()
        else:
            assert not any(v.requires_grad for v in m.parameters())
        probe(m,p,name,"direction",make())
        objects=membership()
        save("membership.csv",objects)
        probe(m,p,name,"labels",objects)
