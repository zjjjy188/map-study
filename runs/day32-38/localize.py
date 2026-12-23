"""固定分区法。只读图像、文字和题目所问坐标轴，不使用目标坐标设置遮挡位置。"""
import json
import sys
import torch
from inventory import HERE,read,save
from word_probe import common
from safetensors.torch import load_file

def build():
    bank=read("word_questions.csv")
    qs=[r for r in bank if r["task"]=="label"]
    axes={r["image"]:r["axis"] for r in read("pairs.csv")}
    return [dict(image=r["shown"],source=r["image"],prompt=r["prompt"],
                 pair=r["pair"],axis=axes[r["image"]]) for r in qs]

@torch.inference_mode()
def run(m,p,name):
    qs=build()
    def token_ids(words):
        return [p.tokenizer.encode(" "+s,add_special_tokens=False)[0] for s in words]
    yes,no=token_ids(["yes","Yes"]),token_ids(["no","No"])
    output=[]
    for batch in common.chunks(qs,12):
        x=common.inputs(p,batch)
        original=x.pixel_values
        assert original.shape[-2:]==(512,512)
        background=original.mean((-1,-2),keepdim=True)
        vals=[]
        for side in (0,1):
            mask=torch.zeros_like(original,dtype=torch.bool)
            for j,r in enumerate(batch):
                # 左/上保留前 60%，右/下保留后 60%，两侧共用约 20%。
                keep=slice(0,307) if side==0 else slice(205,512)
                if r["axis"]=="x":
                    mask[j,...,:,keep]=True
                else:
                    mask[j,...,keep,:]=True
            x["pixel_values"]=torch.where(mask,original,background)
            v=m(**x,use_cache=False).logits[:,-1].float()
            vals.append((v[:,yes].logsumexp(1)-v[:,no].logsumexp(1)).tolist())
        for r,a,b in zip(batch,*vals):
            output.append(dict(image=r["source"],shown=r["image"],pair=r["pair"],
                               axis=r["axis"],early=a,late=b,delta=a-b))
    save("local_"+name+".csv",output)
    print(name,len(output),flush=True)

if __name__=="__main__":
    m,p=common.setup()
    run(m,p,"base")
    common.attach(m)
    m.eval()
    params={k:v for k,v in m.named_parameters() if v.requires_grad}
    for name in ["2023","2024","2025"]:
        folder=HERE.parent/"day26-31" if name=="2023" else HERE/name
        path=folder/"adapter.safetensors"
        assert common.digest(path)==json.loads((folder/"train.json").read_text())["adapter_sha256"]
        state=load_file(str(path))
        assert params.keys()==state.keys()
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(state[k])
                assert torch.equal(v.cpu(),state[k])
        run(m,p,name)
