"""探索性分析。固定城市和乡村分组，穷举组内所有一对一错排及原配。"""
import re,csv,math
from collections import Counter
from functools import lru_cache
from score import HERE,load,check

def words(text):
    return set(re.findall(r'[a-z0-9]+',text.lower()))

def distribution(matrix):
    @lru_cache(None)
    def dp(mask):
        j=mask.bit_count()
        if j==len(matrix):
            return Counter({0:1})
        out=Counter()
        for k,v in enumerate(matrix[j]):
            if not mask&(1<<k):
                for score,count in dp(mask|(1<<k)).items():
                    out[score+v]+=count
        return out
    return dp(0)

def main():
    images,refs,idx,_=load()
    totals=Counter({0:1})
    actual=0
    with (HERE/'matching.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','prediction_image','reference_image','unique_matches','shared_words'])
        for split in ['Urban','Rural']:
            group=[i for i in images if refs[i]['split']==split]
            matrix=[]
            for i in group:
                row=[]
                for j in group:
                    match=words(idx['B',i]['description']) & words(refs[j]['reference'])
                    w.writerow([split,i,j,len(match),' '.join(sorted(match))])
                    row.append(len(match))
                matrix.append(row)
            hist=distribution(matrix)
            check(sum(hist.values())==math.factorial(len(group)),'排列数量错误')
            actual+=sum(row[k] for k,row in enumerate(matrix))
            merged=Counter()
            for a,n in totals.items():
                for b,m in hist.items():
                    merged[a+b]+=n*m
            totals=merged
    with (HERE/'permutations.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['total_unique_overlap','permutations','observed'])
        for k in sorted(totals):
            w.writerow([k,totals[k],int(k==actual)])
    n=sum(totals.values())
    print('observed',actual,'mean',sum(k*v for k,v in totals.items())/n,
          'at least observed',sum(v for k,v in totals.items() if k>=actual),'of',n)

if __name__=='__main__':
    main()
