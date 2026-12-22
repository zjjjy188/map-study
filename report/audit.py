"""本地复核 250 张评测图的重叠、长度与试跑预测。"""
import csv,hashlib,sys
from pathlib import Path
from score import HERE, load, read, check
from sentencepiece import SentencePieceProcessor

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    root=HERE.parent/'MapReader'
    sp=SentencePieceProcessor(model_file=sys.argv[1])
    check(sp.eos_id()==2 and sp.encode("The")==[450],'分词器不一致')
    images,refs,idx,digest=load()
    train={sha(p):p.name for p in (root/'data/MapTrain/Map_samples').glob('*.jpg')}
    rows=[]
    for image,r in refs.items():
        key=sha(root/image)
        tokens=sp.encode(r['reference'])
        rows.append([image,r['split'],key,train.get(key,''),int(image in images),len(tokens)])
    check({r[0] for r in rows if r[3]}==set(read('manifest.json')['training_overlap_sha256']),'重叠清单有变化')
    check(len(train)==200,'训练图数异常')
    with (HERE/'coverage.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image','split','sha256','same_train_image','pilot','reference_tokens_no_eos'])
        w.writerows(rows)
    for split in ['Urban','Rural','All','Pilot']:
        subset=[r for r in rows if split=='All' or r[1]==split or (split=='Pilot' and r[4])]
        print(split,len(subset),len(set(r[2] for r in subset)),sum(bool(r[3]) for r in subset),sum(r[5]>160 for r in subset),max(r[5] for r in subset))
    with (HERE/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image','split','ref_tokens','A_ids','A_repeat_ids','B_content_tokens','B_continuation'])
        for i in images:
            for g in ('A','A_repeat','B'):
                r=idx[g,i]
                check(sp.decode(r['new_token_ids']).strip()==r['description'],'解码不符')
            b=idx['B',i]
            w.writerow([Path(i).stem,b['split'],len(sp.encode(refs[i]['reference'])),idx['A',i]['new_token_ids'],idx['A_repeat',i]['new_token_ids'],sum(t!=2 for t in b['new_token_ids']),b['description']])
    print(digest)

if __name__=='__main__':
    main()
