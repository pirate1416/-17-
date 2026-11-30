"""KcELECTRA 긍정 확률을 미리 계산해 저장한다. 모델은 한 번만 돌리고 후처리 실험은 로컬에서 한다.
  기본: 정답 라벨 절 213개 (어미 정규화 입력) → data/clause_probs.json
  --texts: 문자열 목록 JSON (이미 정규화된 입력) → {텍스트: 확률}"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from absa import SentimentModel, normalize_clause

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gold", default="data/eval_clauses_gold.tsv")
ap.add_argument("--texts")
ap.add_argument("--out", default="data/clause_probs.json")
a = ap.parse_args()
m = SentimentModel(a.model)
if a.texts:
    texts = json.load(open(a.texts, encoding="utf-8"))
    res = {t: round(float(p), 4) for t, p in zip(texts, m.positive_prob(texts))}
else:
    rows = list(csv.DictReader(open(a.gold, encoding="utf-8"), delimiter="\t"))
    res = {r["cid"]: round(float(p), 4) for r, p in zip(rows, m.positive_prob([normalize_clause(r["clause"]) for r in rows]))}
json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
print("PROBS_JSON", json.dumps(res, ensure_ascii=False))
