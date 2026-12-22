"""用相同参考、等长截短参考及模型输出检查分数。截短参考是合成对照。"""
import json,math
from score import HERE,score,load,tokenize,check

def main():
    images,refs,idx,_=load()
    lines=tokenize([refs[i]['reference'] for i in images]+[idx['B',i]['description'] for i in images])
    refs,hyp=lines[:10],lines[10:]
    short=[' '.join(r.split()[:len(h.split())]) for r,h in zip(refs,hyp)]
    result={}
    for name,text in [('self',refs),('reference_prefix_control',short),('B',hyp)]:
        n=sum(len(h.split()) for h in text)
        refn=sum(len(r.split()) for r in refs)
        scores=score(refs,text)
        result[name]=dict(words=n,bleu_brevity_penalty=math.exp(min(0,1-refn/n)),scores_x100=[s*100 for s in scores])
    check(result['self']['scores_x100'][3]>99.9 and result['self']['scores_x100'][4]>90,'自对照异常')
    check(result['reference_prefix_control']['words']==result['B']['words']==81,'等长检验失败')
    (HERE/'controls.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(result)

if __name__=='__main__':
    main()
