"""独立穷举排列与对照。只依赖标准库。"""
from itertools import permutations
from collections import Counter
import csv,json,math
from pairing import words
from score import HERE,DATA,load,check

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    names,refs,idx,sha=load()
    check(sha=='8b2b887dc6c3d6d1ac8d7f93291778a34265fde556a736dd62bb6844d37345c3','结果包变化')
    pairs=rows(HERE/'paired.csv')
    check([p['image'] for p in pairs]==[i.split('/')[-1][:-4] for i in names],'图片错位')
    for i,p in zip(names,pairs):
        check(p['B_continuation']==idx['B',i]['description'] and p['A_ids']==p['A_repeat_ids']=='[2]','逐图表错位')
    coverage=rows(HERE/'coverage.csv')
    check(len(coverage)==len({r['sha256'] for r in coverage})==250,'重复图')
    check(sum(int(r['reference_tokens_no_eos'])>160 for r in coverage)==136,'参考长度异常')
    audit=rows(DATA/'train-context-audit.csv')
    check(len(audit)==200 and all(r['first_label']=='450' and r['last_label']=='2' and r['full_target']==r['A_match']=='True' for r in audit),'标签核对失败')
    check(sum(r['B_match']=='True' for r in audit)==185,'前缀核对失败')
    expected={('Urban','A'),('Rural','A'),('All','A'),
              ('Urban','B'),('Rural','B'),('All','B')}
    metrics=rows(HERE/'metrics.csv')
    check(len(metrics)==6 and {(r['split'],r['group']) for r in metrics}==expected,'分组缺失')
    controls=json.loads((HERE/'controls.json').read_text(encoding='utf8'))
    for r in metrics:
        size={'Urban':8,'Rural':2,'All':10}[r['split']]
        check(int(r['n'])==size and int(r['nonempty'])==(size if r['group']=='B' else 0),'样本数量变化')
        values=[float(value) for key,value in r.items() if key.endswith('_x100')]
        check(len(values)==6 and all(math.isfinite(v) and v>=0 for v in values),'指标异常')
        if r['group']=='A':
            check(not any(values),'空组得分不符')
        elif r['split']=='All':
            check(all(math.isclose(x,y,rel_tol=1e-8) for x,y in zip(values,controls['B']['scores_x100'])),'合并组计分不一致')
    clip=rows(HERE/'clip.csv')
    ids={r['image'] for r in clip}
    check(len(ids)==len(clip)==5 and all(max(ids,key=lambda k:float(r[k]))==r['image'] for r in clip),'检索结果变化')
    direction=rows(HERE/'direction.csv')
    check(len(direction)==4 and sum(float(r['margin'])>0 for r in direction)==3,'方位统计变化')
    check(all(abs(float(r['expected_cos'])-float(r['reversed_cos'])-float(r['margin']))<2e-6 for r in direction),'方位分差错误')
    out=[]
    for excluded in (set(),set('the of in a an and to on at for is'.split())):
        h=Counter({0:1})
        actual=0
        for split in ['Urban','Rural']:
            group=[i for i in names if refs[i]['split']==split]
            m=[[len((words(idx['B',i]['description'])-excluded)&words(refs[j]['reference'])) for j in group] for i in group]
            actual+=sum(row[i] for i,row in enumerate(m))
            sums=Counter(sum(row[col] for row,col in zip(m,order)) for order in permutations(range(len(m))))
            updated=Counter()
            for a,x in h.items():
                for b,y in sums.items():
                    updated[a+b]+=x*y
            h=updated
        if not excluded:
            check(h=={int(r['total_unique_overlap']):int(r['permutations']) for r in rows(HERE/'permutations.csv')},'两种排列算法结果不同')
        n=sum(h.values())
        out.append(dict(excluded=sorted(excluded),observed=actual,mean=sum(k*v for k,v in h.items())/n,
                        at_least_observed=sum(v for k,v in h.items() if k>=actual),total=n))
    print(json.dumps(out,indent=2))
    (HERE/'sensitivity.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
