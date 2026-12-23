"""首步分数全量对照与开放生成。不同提示共用同一组十图。"""
import argparse
import json
import torch
from common import OUT, DB, PILOT, PROMPT, inputs, chunks, attach, setup, save, digest

@torch.inference_mode()
def evaluate(m, p, mode, stage):
    rows = []
    if stage == "first":
        for dot in [True, False]:
            for group in chunks(DB["items"], 8):
                q = PROMPT if dot else PROMPT.removesuffix(".")
                x = inputs(p, [dict(image=i["image"], prompt=q) for i in group])
                v = m(**x, use_cache=False).logits[:, -1].float()
                assert torch.isfinite(v).all()
                probs = v.softmax(-1)
                for i, item in enumerate(group):
                    rows.append(dict(image=item["image"], dot=int(dot), top=int(v[i].argmax()),
                                     the=float(v[i,378]), eos=float(v[i,49279]),
                                     p_the=float(probs[i,378]), p_eos=float(probs[i,49279]),
                                     margin=float(v[i,378]-v[i,49279])))
        save("first_"+mode+".csv", rows)
        return
    settings = [("A", DB["items"], PROMPT, ""),
                ("B", PILOT, PROMPT, " The map depicts"),
                ("C", PILOT, "Name two visible map features and describe their relative positions. Use only labels visible on the map.", "")]
    for tag, items, q, prefix in settings:
        for group in chunks(items, 10):
            x = inputs(p, [dict(image=i["image"], prompt=q) for i in group], prefix)
            seq = m.generate(**x, max_new_tokens=256, do_sample=False, num_beams=1)
            for item, ids in zip(group, seq[:, x.input_ids.shape[1]:].tolist()):
                stop = 49279 in ids
                if stop:
                    ids = ids[:ids.index(49279)]
                text = p.tokenizer.decode(ids,skip_special_tokens=True).strip()
                rows.append(dict(image=item["image"], split=item["split"], setting=tag,
                                 tokens=len(ids), stopped=int(stop), first=ids[0] if ids else 49279,
                                 text="\n".join(line.rstrip() for line in text.split("\n"))))
            print(mode,tag,len(rows),flush=True)
    save("captions_"+mode+".csv",rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["first","captions"])
    args = parser.parse_args()
    m,p = setup()
    meta = json.loads((OUT/"train.json").read_text())
    assert digest(OUT/"adapter.safetensors")==meta["adapter_sha256"]
    evaluate(m,p,"base",args.stage)
    attach(m,restore=True)
    m.eval()
    evaluate(m,p,"lora",args.stage)
