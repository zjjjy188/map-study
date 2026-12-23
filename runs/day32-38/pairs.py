"""只使用标注文字及坐标生成模板，标签单独保存。"""
from inventory import read, save

def make():
    index={(r["region"],r["image"].split("/")[-1]):r["image"]
           for r in read("inventory.csv") if int(r["eligible"])}
    questions=[]
    used=set()
    for r in read("anchors.csv"):
        key=(r["region"],r["file"])
        assert key not in used
        used.add(key)
        x,y,u,v=[int(r[k]) for k in ("x1","y1","x2","y2")]
        assert min(x,y,u,v)>=0 and max(x,y,u,v)<256
        horizontal=abs(x-u)>abs(y-v)
        choices=("left","right") if horizontal else ("above","below")
        gap=(x-u) if horizontal else (y-v)
        assert abs(gap)>=40
        for rev in (0,1):
            a,b=(r["second"],r["first"]) if rev else (r["first"],r["second"])
            answer=choices[int(gap>0)^rev]
            for swap in (0,1):
                opt=choices[::-1] if swap else choices
                prompt=(f'Compare the centers of the map labels "{a}" and "{b}". '
                        f'Where is "{a}" relative to "{b}"? '
                        f'A: {opt[0]}. B: {opt[1]}. Reply with A or B only.')
                questions.append(dict(image=index[key],axis="x" if horizontal else "y",
                                      gap=abs(gap),reverse=rev,swap=swap,prompt=prompt,
                                      answer="AB"[opt.index(answer)]))
    assert {k[1] for k in set(index)-used}=={"12_12.jpg","16_164.jpg"}
    assert len(used)==27 and len(questions)==108
    return questions

if __name__=="__main__":
    q=make()
    save("pairs.csv",q)
    print(sum(r["axis"]=="x" for r in q)//4, min(r["gap"] for r in q))
