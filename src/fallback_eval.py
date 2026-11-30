"""측면 없는 절 보완 실험: (game) 게임성으로 채우기, (prev) 앞 절 측면 물려받기.
개발용 리뷰(rid 0~29)에서 비교 → F1이 오르지 않아 채택하지 않음. 실행: python src/fallback_eval.py dev"""
import sys,csv,json,collections; sys.path.insert(0,'src')
from absa import tag_aspects
rows=list(csv.DictReader(open('data/eval_clauses_gold.tsv'),delimiter='\t'))
P=json.load(open('data/clause_probs.json'))
def run(half, fallback=None, conf=0.0):
    rs=[r for r in rows if (int(r['rid'])<30)==(half=='dev') and r['gold_sentiment']!='U']
    gold,pred=collections.defaultdict(set),collections.defaultdict(set)
    byrev=collections.defaultdict(list)
    for r in rs: byrev[r['rid']].append(r)
    for rid,cl in byrev.items():
        tags=[tag_aspects(r['clause'],3) for r in cl]
        for i,r in enumerate(cl):
            p=P[r['cid']]; s='P' if p>=.5 else 'N'
            if r['gold_sentiment'] in ('P','N'):
                for a in filter(None,r['gold_aspects'].split(',')): gold[rid].add((a,r['gold_sentiment']))
            t=tags[i]
            if not t and fallback and abs(p-.5)>=conf:
                if fallback=='game': t=['게임성']
                elif fallback=='prev' and i>0: t=tags[i-1]
            for a in t: pred[rid].add((a,s))
    tp=fp=fn=0
    for rid in set(gold)|set(pred):
        g,s=gold[rid],pred[rid]; tp+=len(g&s); fp+=len(s-g); fn+=len(g-s)
    pr=tp/(tp+fp); rc=tp/(tp+fn); return tp,tp+fp,tp+fn,round(pr,3),round(rc,3),round(2*pr*rc/(pr+rc),3)
half=sys.argv[1]
print('base',run(half))
for fb in ('game','prev'):
    for c in (0,.2,.3,.4,.45):
        print(fb,c,run(half,fb,c))
