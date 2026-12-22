"""在仓库根目录运行 python report/score.py。仅对已归档的固定试跑计分。"""
from pathlib import Path
import csv, hashlib, json, subprocess, zipfile
from collections import Counter

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'runs/mapeval-db'
def read(name):
    return json.loads((DATA / name).read_text(encoding='utf-8-sig'))

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def load():
    pilot = read('pilot-10.json')
    full = read('manifest.json')
    refs = {i['image']: i for i in full['items']}
    images = [i['image'] for i in pilot['items']]
    check(len(refs)==len(full['items'])==250 and Counter(i['split'] for i in refs.values())=={'Urban':200,'Rural':50}, '全量清单不符')
    check(len(set(images))==len(images)==10 and not set(images).intersection(full['training_overlap_sha256']), '重复或泄漏')
    check(all(refs[i['image']]==i and i['reference'].strip() for i in pilot['items']), '参考描述不一致')
    archive=DATA/'pilot-10.results.zip'
    with zipfile.ZipFile(archive) as z:
        check(json.loads(z.read('pilot-10.json'))==pilot,'归档清单不符')
        rows=[json.loads(l) for l in z.read('pilot-10.results.jsonl').splitlines()]
    idx={(r['group'],r['image']):r for r in rows}
    check(len(rows)==len(idx)==30 and set(idx)=={(g,i) for i in images for g in ('A','B','A_repeat')},'缺失、重复或未知预测')
    check(len({r['checkpoint'] for r in rows})==1,'权重不一致')
    for r in rows:
        i,g=r['image'],r['group']
        check(r['split']==refs[i]['split'] and r['lora_rank']==8 and '/25/' in r['checkpoint'],'分组或模型不符')
        check(r['prompt']==pilot['prompt']+(' The map depicts' if g=='B' else ''),'提示不符')
        check(bool(r['description'].strip())==(g=='B') and (g=='B' or r['new_token_ids']==[2]), '归档行为变化')
    return images,refs,idx,hashlib.sha256(archive.read_bytes()).hexdigest()

def java(folder,argv,s):
    p=subprocess.run(['java',*argv],cwd=folder,input=s,encoding='utf-8',capture_output=True,timeout=180,check=True)
    return p.stdout.splitlines()

def tokenize(lines):
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb
    tokens=java(Path(ptb.__file__).parent,['-cp',ptb.STANFORD_CORENLP_3_4_1_JAR,'edu.stanford.nlp.process.PTBTokenizer','-preserveLines','-lowerCase'],'\n'.join(s.replace('\n',' ') for s in lines)+'\n')
    check(len(tokens)==len(lines),'PTB 行数变化')
    return [' '.join(t for t in line.split() if t not in ptb.PUNCTUATIONS) for line in tokens]

def meteor(ref,hyp):
    from pycocoevalcap.meteor import meteor as met
    folder=Path(met.__file__).parent
    args=['-Xmx2G','-jar',met.METEOR_JAR,'-','-','-stdio','-l','en','-norm']
    with subprocess.Popen(['java',*args],cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf-8') as proc:
        def ask(q):
            print(q,file=proc.stdin,flush=True)
            line=proc.stdout.readline().strip()
            check(line,'METEOR 无响应')
            return line
        try:
            stats=[ask(f'SCORE ||| {r} ||| {h}') for r,h in zip(ref,hyp)]
            ask('EVAL ||| '+' ||| '.join(stats))
            for _ in stats[1:]:
                proc.stdout.readline()
            return float(proc.stdout.readline())
        finally:
            proc.kill()

def score(ref,hyp):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    if not any(hyp):
        return [0.0]*6
    check(all(hyp),'本试跑仅支持组内全空或全非空')
    r,h=({i:[s] for i,s in enumerate(lines)} for lines in (ref,hyp))
    return [*Bleu(4).compute_score(r,h,verbose=0)[0],meteor(ref,hyp),Cider().compute_score(r,h)[0]]

def main():
    images,refs,idx,digest=load()
    raw=[refs[i]['reference'] for i in images]+[idx['B',i]['description'] for i in images]
    tok=tokenize(raw)
    check(all(tok),'非空样本分词后为空')
    values=[]
    for split in ('Urban','Rural','All'):
        ids=[j for j,i in enumerate(images) if split=='All' or refs[i]['split']==split]
        for g in ('A','B'):
            ref=[tok[j] for j in ids]
            hyp=[tok[j+10] if g=='B' else '' for j in ids]
            scores=score(ref,hyp)
            values.append([split,g,len(ids),sum(map(bool,hyp)),sum(len(s.split()) for s in ref),sum(len(s.split()) for s in hyp),*[f'{v*100:.10g}' for v in scores]])
    with (HERE/'metrics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['split','group','n','nonempty','reference_words','generated_words','BLEU1_x100','BLEU2_x100','BLEU3_x100','BLEU4_x100','METEOR_x100','CIDEr_x100'])
        w.writerows(values)
    print('SHA256',digest)
    for row in values: print(*row)

if __name__=='__main__':
    main()
