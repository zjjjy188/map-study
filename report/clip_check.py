"""固定五图及五个候选文本，报告余弦相似度，不与 MapReader 分数混用。"""
import csv,hashlib,sys
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPTokenizerFast,CLIPImageProcessor
from score import load,HERE,check

CASES={
 '16_4007':'A map of Lake Concord and Sunset Park.',
 '16_3457':'A map of Thompson Road and Orchard Drive.',
 '15_550':'A map of Peter Cooper Village and StuyTown.',
 '16_310':'A map of Heather Garden and Billings Lawn.',
 '14_75':'A map of Mott Haven and the Harlem River.'}
RELATIONS={
 '16_4007':('Sunset Park is on the {} side of Lake Concord.','right','left'),
 '15_550':('Peter Cooper Village is {} StuyTown.','above','below'),
 '16_310':('Heather Garden is {} Billings Lawn.','above','below'),
 '14_75':('Mott Haven is on the {} side of the river.','right','left')}

@torch.inference_mode()
def main():
    folder=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(folder))
    from openai_clip_model import build_model
    weights=folder/'ViT-B-32.pt'
    check(hashlib.sha256(weights.read_bytes()).hexdigest()=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af','CLIP 权重不符')
    model=build_model(torch.jit.load(str(weights),map_location='cpu').state_dict()).float().eval()
    torch.set_num_threads(4)
    proc=CLIPImageProcessor.from_pretrained(folder/'clip')
    tokenizer=CLIPTokenizerFast.from_pretrained(folder/'clip')
    images,_,_,_=load()
    lookup={Path(p).stem:HERE.parent/'MapReader'/p for p in images}
    inputs=[Image.open(lookup[k]).convert('RGB') for k in CASES]
    pixels=proc(images=inputs,return_tensors='pt').pixel_values
    text=tokenizer(list(CASES.values()),padding='max_length',max_length=77,return_tensors='pt').input_ids
    norm=torch.nn.functional.normalize
    features=norm(model.encode_image(pixels))
    sims=features@norm(model.encode_text(text)).T
    assert sims.shape==(5,5) and torch.isfinite(sims).all()
    with (HERE/'clip.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['image','intended_text',*CASES,'best_id','intended_rank'])
        for j,(k,row) in enumerate(zip(CASES,sims)):
            w.writerow([k,CASES[k],*[f'{x:.6f}' for x in row],list(CASES)[int(row.argmax())],1+int((row>row[j]).sum())])
    print(sims)
    print('top1',int((sims.argmax(1)==torch.arange(5)).sum()),'/ 5')
    with (HERE/'direction.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['image','expected','reversed','expected_cos','reversed_cos','margin'])
        for k,(template,a,b) in RELATIONS.items():
            prompts=[template.format(a),template.format(b)]
            tokens=tokenizer(prompts,padding='max_length',max_length=77,return_tensors='pt').input_ids
            pos,neg=features[list(CASES).index(k)]@norm(model.encode_text(tokens)).T
            w.writerow([k,*prompts,*[f'{x:.6f}' for x in (pos,neg,pos-neg)]])

if __name__=='__main__':
    main()
