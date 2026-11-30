"""평가: (1) 분류 모델 비교 (2) 측면 태깅 v1/v2 (3) 절 단위 감정 정확도.

    python src/evaluate.py --out /content/drive/MyDrive/steam_absa
"""
import argparse
import csv
import json
import os

from absa import ASPECTS, SentimentModel, normalize_clause, tag_aspects

GOLD = os.path.join(os.path.dirname(__file__), "..", "data", "eval_clauses_gold.tsv")
DEV_MAX_RID = 29  # 리뷰 0~29 = 사전 보강용(개발), 30~59 = 평가용


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def aspect_scores(rows, version):
    per = {a: [0, 0, 0] for a in ASPECTS}
    for r in rows:
        g = set(filter(None, r["gold_aspects"].split(",")))
        p = set(tag_aspects(r["clause"], version))
        for a in ASPECTS:
            per[a][0] += a in g and a in p
            per[a][1] += a in p and a not in g
            per[a][2] += a in g and a not in p
    micro = prf(*[sum(v[i] for v in per.values()) for i in range(3)])
    return {"micro": micro, "per_aspect": {a: prf(*v) for a, v in per.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    res = {}

    # (1) 리뷰 단위 분류: BiLSTM(참조 코드) vs KcELECTRA, 같은 테스트셋 24,974건
    for name in ("bilstm", "kcelectra"):
        path = os.path.join(args.out, f"{name}_test.json")
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            res[name] = {k.replace("test_", ""): round(v, 4) for k, v in d.items()
                         if k.replace("test_", "") in ("accuracy", "f1", "precision", "recall")}

    rows = list(csv.DictReader(open(GOLD, encoding="utf-8"), delimiter="\t"))
    test = [r for r in rows if int(r["rid"]) > DEV_MAX_RID]

    # (2) 측면 태깅: 키워드 사전 v1 vs v2 (평가용 절반)
    res["aspect_v1"] = aspect_scores(test, 1)
    res["aspect_v2"] = aspect_scores(test, 2)

    # (3) 절 단위 감정: 측면이 있고 긍정/부정이 분명한 절 (전체 정답셋)
    target = [r for r in rows if r["gold_aspects"] and r["gold_sentiment"] in ("P", "N")]
    model = SentimentModel(os.path.join(args.out, "kcelectra"))
    raw_probs = model.positive_prob([r["clause"] for r in target])
    probs = model.positive_prob([normalize_clause(r["clause"]) for r in target])
    gold = [r["gold_sentiment"] == "P" for r in target]
    pred = [p >= 0.5 for p in probs]
    raw_pred = [p >= 0.5 for p in raw_probs]
    review_label = [r["review_label"] == "1" for r in target]
    acc = lambda a, b: round(sum(x == y for x, y in zip(a, b)) / len(a), 3)
    res["clause_sentiment"] = {
        "n": len(target),
        "kcelectra_on_clause_raw": acc(raw_pred, gold),
        "kcelectra_on_clause_normalized": acc(pred, gold),
        "review_label_as_clause": acc(review_label, gold),  # 리뷰 전체 라벨을 그대로 쓰면?
        "clauses_disagreeing_with_review": round(1 - acc(review_label, gold), 3),
    }
    res["clause_errors"] = [{"clause": r["clause"], "normalized": normalize_clause(r["clause"]),
                             "gold": r["gold_sentiment"], "pos_prob": round(p, 3)}
                            for r, p, g in zip(target, probs, gold) if (p >= 0.5) != g]

    print(json.dumps({k: v for k, v in res.items() if k != "clause_errors"}, ensure_ascii=False, indent=2))
    print("\n틀린 절:")
    for e in res["clause_errors"]:
        print(f"  [{e['gold']}] {e['pos_prob']:.2f}  {e['clause']}  →  {e['normalized']}")
    with open(os.path.join(args.out, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
