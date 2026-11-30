"""정답 라벨 절 213개에 대한 KcELECTRA 긍정 확률을 저장한다 (어미 정규화 입력).
모델은 한 번만 돌리고, 후처리 규칙 실험은 이 파일로 로컬에서 한다."""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from absa import SentimentModel, normalize_clause

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gold", default="data/eval_clauses_gold.tsv")
ap.add_argument("--out", default="data/clause_probs.json")
a = ap.parse_args()
rows = list(csv.DictReader(open(a.gold, encoding="utf-8"), delimiter="\t"))
probs = SentimentModel(a.model).positive_prob([normalize_clause(r["clause"]) for r in rows])
json.dump({r["cid"]: round(float(p), 4) for r, p in zip(rows, probs)}, open(a.out, "w"))
print("PROBS_JSON", json.dumps({r["cid"]: round(float(p), 4) for r, p in zip(rows, probs)}))
