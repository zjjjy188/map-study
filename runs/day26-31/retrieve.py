"""受地图内容检索任务启发，在 MapEval-DB 按候选集规模评估 CLIP。"""
from pathlib import Path
import sys
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPTokenizerFast
from common import DB, ROOT, OUT, chunks, digest, save

assets = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(assets))
from openai_clip_model import build_model

@torch.inference_mode()
def main(multi):
    weights = assets/"ViT-B-32.pt"
    assert digest(weights)=="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    torch.set_num_threads(4)
    model = build_model(torch.jit.load(str(weights),map_location="cpu").state_dict()).float().eval()
    proc = CLIPImageProcessor.from_pretrained(assets/"clip")
    tokenizer = CLIPTokenizerFast.from_pretrained(assets/"clip")
    visual, texts, lengths = [],[],[]
    rows = DB["items"]
    for batch in chunks(rows,16):
        images = [Image.open(ROOT/"MapReader"/r["image"]).convert("RGB") for r in batch]
        captions = [r["reference"] for r in batch]
        ids = tokenizer(captions,verbose=False,add_special_tokens=False).input_ids
        lengths.extend(len(a)+2 for a in ids)
        visual.append(model.encode_image(proc(images=images,return_tensors="pt").pixel_values))
        if multi:
            parts = [list(chunks(a,75)) for a in ids]
            flat = [w for group in parts for w in group]
            packed = [[49406]+w+[49407]*(76-len(w)) for w in flat]
            embedding = torch.nn.functional.normalize(model.encode_text(torch.tensor(packed)))
            weights = torch.tensor([len(w) for w in flat]).unsqueeze(1)
            vectors = (embedding*weights).split([len(g) for g in parts])
            texts.append(torch.stack([v.sum(0) for v in vectors]))
        else:
            tokens = tokenizer(captions,padding="max_length",max_length=77,truncation=True,return_tensors="pt")
            texts.append(model.encode_text(tokens.input_ids))
    norm = torch.nn.functional.normalize
    sims = norm(torch.cat(visual)) @ norm(torch.cat(texts)).T
    assert sims.shape==(250,250) and torch.isfinite(sims).all()
    detail, summary = [],[]
    for label in ["all","clean","Urban","Rural"]:
        ids=[i for i,r in enumerate(rows) if label=="all" or label==r["split"] or
             (label=="clean" and r["image"] not in DB["training_overlap_sha256"])]
        for way,matrix in [("image_to_text",sims),("text_to_image",sims.T)]:
            sub = matrix[ids][:,ids]
            order = sub.argsort(descending=True,stable=True)
            ranks = order.argsort().diag()+1
            for j,i in enumerate(ids):
                detail.append(dict(pool=label,direction=way,image=rows[i]["image"],rank=int(ranks[j]),
                                   best=rows[ids[int(order[j,0])]]["image"],score=float(sub[j,j]),
                                   text_length=lengths[i]))
            summary.append(dict(pool=label,direction=way,n=len(ids),top1=int((ranks<=1).sum()),
                                top5=int((ranks<=5).sum()),top10=int((ranks<=10).sum()),
                                truncated=0 if multi else sum(lengths[i]>77 for i in ids)))
    stem = "retrieval_windows" if multi else "retrieval"
    save(stem+".csv",detail)
    save(stem+"_summary.csv",summary)
    print(summary[:4])
if __name__=="__main__":
    main("--windows" in sys.argv)
