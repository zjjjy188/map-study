"""以本地上游文本处理器重建标签，同时核验生成时的因果掩码与位置编码。"""
import csv,json,runpy,sys
from score import DATA,HERE,read,check
import torch

def main():
    torch.set_num_threads(1)
    api=runpy.run_path(str(HERE.parent/'MapReader/utils/utils/language.py'))
    tok=api['llama2_tokenizer'](sys.argv[1],signal_type='base')
    process=api['llama2_text_processor'](tok,max_target_length=1536,image_length=1225)
    prompt=read('pilot-10.json')['prompt']
    contexts=[]
    for q in (prompt,prompt+' The map depicts',prompt.removesuffix('.')):
        batch=process('','<EOI>'+q)
        size=int(batch['context_length'].item())
        seq=batch['input_ids'][0,:size]
        _,mask,pos=api['get_masks_and_position_ids'](seq,batch['image_rope_mask'][:,:size])
        check(pos.equal(batch['position_ids'][:,:size]),'位置编码不符')
        check(mask.equal(batch['attention_mask'][:,:,:size,:size]),'因果掩码不符')
        contexts.append((batch,size))
    def matches(t,k):
        b,n=contexts[k]
        return all(t[f][0,:n].equal(b[f][0,:n]) for f in (
            'input_ids','vision_expert_mask','image_embed_mask','image_rope_mask','position_ids'))
    with (HERE.parent/'transfer/MapTrain_captions_check.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    with (DATA/'train-context-audit.csv').open(encoding='utf-8-sig',newline='') as f:
        prior={r['Map']:r for r in csv.DictReader(f)}
    check(len(rows)==len(prior)==200,'样本数异常')
    n,m,k=[x[1] for x in contexts]
    for row in rows:
        s=row['Map description']
        t=process(s,prompt)
        check(int(t['context_length'].item())==n and matches(t,0),'A 上下文异常')
        labels=t['labels'][0]
        target=tok.encode(s,add_special_tokens=False)+[tok.eos_token_id]
        check(labels.tolist()==[-100]*n+target+[-100]*(1536-n-len(target)),'标签或截断异常')
        old=prior[row['Map']]
        check((int(old['first_label']),int(old['last_label']),int(old['target_tokens_with_eos']))==(target[0],target[-1],len(target)),'旧标签统计不符')
        check(matches(t,1)==(old['B_match']=='True'),'B 前缀不符')
        check(t['attention_mask'][:,:,:n,:n].equal(contexts[0][0]['attention_mask'][:,:,:n,:n]),'训练因果掩码不符')
    result=dict(train_rows=len(rows),A_context=n,B_context=m,no_period_context=k,
                A_last_ids=contexts[0][0]['input_ids'][0,n-4:n].tolist(),
                no_period_last_ids=contexts[2][0]['input_ids'][0,k-4:k].tolist(),
                train_positions_and_labels_match=True,inference_causal_mask_matches=True)
    print(result)
    (HERE/'context.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
