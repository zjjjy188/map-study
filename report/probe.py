"""在 MapReader/runs/pilot-ab/ 下与归档 infer.py 并列。仅供下次云端诊断。"""
import argparse
import json
from pathlib import Path
import torch
import infer as x

def scores(logits, first, eos):
    v=logits[0,-1].detach().float()
    if not torch.isfinite(v).all():
        raise ValueError('首步分数存在非有限值')
    def rank(k):
        return int((v>v[k]).sum().item())+1
    return dict(best=int(v.argmax()),first_id=first,eos_id=eos,first=float(v[first]),
                eos=float(v[eos]),first_rank=rank(first),eos_rank=rank(eos),
                margin=float(v[first]-v[eos]))

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--delta',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    opt=parser.parse_args()
    paths=['data/MapTrain/Map_samples/12_38.jpg','data/MapEval-DB/Urban/Map/16_4007.jpg']
    if not all(p.is_file() for p in [opt.delta,*[x.ROOT/p for p in paths]]) or opt.output.exists():
        parser.error('请检查图片、权重和新输出路径')
    args=argparse.Namespace(deepspeed=None,local_rank=0,rank=0,world_size=1,
        model_parallel_size=1,mode='inference',skip_init=True,use_gpu_initialization=True,
        device='cuda',bf16=True,fp16=False,use_lora=False,use_qlora=False,
        use_ptuning=False,lora_rank=8,layer_range=None)
    model,cfg=x.FineTuneTrainCogVLMModel.from_pretrained(x.BASE,args=args,url='local')
    tok=x.llama2_tokenizer(x.TOKENIZER,signal_type='base')
    first,=tok.encode('The',add_special_tokens=False)
    text=x.llama2_text_processor(tok,max_target_length=1536,image_length=cfg.image_length)
    proc=x.get_image_processor(cfg.eva_args['image_size'][0])
    device=next(model.parameters()).device
    model.add_mixin('auto-regressive',x.CachedAutoregressiveMixin())
    with opt.output.open('x',encoding='utf8') as f:
        for condition in ['base','public25']:
            if condition=='public25':
                x.restore_delta(model,cfg,opt.delta,8)
            model.eval()
            for p in paths:
                vision=x.prepare_vision(x.ROOT/p,proc,device)
                for q in (x.PROMPT,x.PROMPT.removesuffix('.')):
                    record={}
                    def capture(module,inputs,out):
                        if not record:
                            record.update(scores(out[0] if isinstance(out,(list,tuple)) else out,first,tok.eos_token_id))
                    hook=model.register_forward_hook(capture)
                    try:
                        result=x.describe(model,tok,text,vision,q,condition)
                    finally:
                        hook.remove()
                    if not record or not result['new_token_ids']:
                        raise RuntimeError('未捕获首步，请核查 SAT 调用路径')
                    record.update(image=p,condition=condition,checkpoint=str(opt.delta) if condition=='public25' else None,
                                  prompt=q,returned=result['new_token_ids'][0])
                    print(json.dumps(record),file=f,flush=True)

if __name__=='__main__':
    main()
