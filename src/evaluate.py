"""평가 (발표 수치를 모두 여기서 재현한다).

  (1) 리뷰 감정 분류: BiLSTM(참조 코드) vs KcELECTRA — 같은 테스트셋 24,974건
  (2) 절 감정 정확도: 어미 정규화 전/후 — 사람 정답 절 142개
  (3) 메인 지표: 리뷰마다 사람이 찾은 (측면, 긍정/부정) 쌍을 시스템이 얼마나 똑같이 찾는가
      평가용 리뷰 30~59번만 사용 (0~29번은 사전·규칙을 고치는 데 썼으므로 제외)
      단계별: 기본 → 측면 사전 보강 → 절 나누기 개선(최종)

    python src/evaluate.py --out /content/drive/MyDrive/steam_absa
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import absa
from absa import SentimentModel, normalize_clause, split_clauses, tag_aspects

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
DEV_MAX_RID = 29  # 리뷰 0~29 = 개발용, 30~59 = 평가용

# 개선 전 절 나누기: '~고'(나열)에서도 나눴다
_SPLIT_BEFORE = re.compile(
    r"(?<!근데)(?<!그런데)(?<=데)\s+|(?<=데도)\s+|(?<=지만)\s+|(?<=으나)\s+"
    r"|(?<=[가-힣]고)[,]?\s+(?!싶|있|나서|나면|말았|계시|갑니다|보니|봤)"
    r"|\s+(?=그런데|근데|하지만|그러나|그래도|다만|반면)|[.!?~\n]+\s*|,\s*")


def split_before(review):
    old, absa._SPLIT = absa._SPLIT, _SPLIT_BEFORE
    try:
        return split_clauses(review)
    finally:
        absa._SPLIT = old


def load_gold():
    rows = list(csv.DictReader(open(os.path.join(DATA, "eval_clauses_gold.tsv"), encoding="utf-8"), delimiter="\t"))
    reviews = {int(r["rid"]): r["text"] for r in
               csv.DictReader(open(os.path.join(DATA, "eval_reviews.tsv"), encoding="utf-8"), delimiter="\t")}
    pairs = defaultdict(set)
    for r in rows:
        rid = int(r["rid"])
        if r["gold_sentiment"] == "U":  # 사람도 판단할 수 없던 절은 리뷰에서 지우고 채점
            reviews[rid] = reviews[rid].replace(r["clause"], ". ")
        elif r["gold_sentiment"] in ("P", "N"):
            for a in filter(None, r["gold_aspects"].split(",")):
                pairs[rid].add((a, r["gold_sentiment"]))
    return rows, reviews, pairs


def pair_eval(reviews, gold, model, splitter, version):
    rids = [i for i in reviews if i > DEV_MAX_RID]
    segs = {i: splitter(reviews[i]) for i in rids}
    flat = [s for i in rids for s in segs[i]]
    probs = dict(zip(flat, model.positive_prob([normalize_clause(s) for s in flat])))
    tp = fp = fn = 0
    cause = {"측면_놓침": 0, "감정_반대": 0, "없는_측면": 0}
    for i in rids:
        pred = {(a, "P" if probs[s] >= 0.5 else "N") for s in segs[i] for a in tag_aspects(s, version)}
        g = gold[i]
        tp += len(g & pred); fp += len(pred - g); fn += len(g - pred)
        pa, ga = {a for a, _ in pred}, {a for a, _ in g}
        for a, _ in g - pred:
            cause["감정_반대" if a in pa else "측면_놓침"] += 1
        cause["없는_측면"] += sum(a not in ga for a, _ in pred - g)
    p, r = tp / (tp + fp), tp / (tp + fn)
    return {"correct": tp, "pred_pairs": tp + fp, "gold_pairs": tp + fn, "precision": round(p, 3),
            "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3), "error_causes": cause}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    res = {}

    # (1) 리뷰 감정 분류
    for name in ("bilstm", "kcelectra"):
        path = os.path.join(args.out, f"{name}_test.json")
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            res[name] = {k.replace("test_", ""): round(v, 4) for k, v in d.items()
                         if k.replace("test_", "") in ("accuracy", "f1", "precision", "recall")}

    model = SentimentModel(os.path.join(args.out, "kcelectra"))
    rows, reviews, gold = load_gold()

    # (2) 절 감정: 측면이 있고 긍정/부정이 분명한 절 (전체 정답셋)
    target = [r for r in rows if r["gold_aspects"] and r["gold_sentiment"] in ("P", "N")]
    ans = [r["gold_sentiment"] == "P" for r in target]
    acc = lambda pred: round(sum(x == y for x, y in zip(pred, ans)) / len(ans), 3)
    res["clause_sentiment"] = {
        "n": len(target),
        "review_label": acc([r["review_label"] == "1" for r in target]),  # 리뷰 전체 라벨을 그대로 쓰면?
        "kcelectra_raw": acc([p >= 0.5 for p in model.positive_prob([r["clause"] for r in target])]),
        "kcelectra_normalized": acc([p >= 0.5 for p in model.positive_prob([normalize_clause(r["clause"]) for r in target])]),
    }

    # (3) 메인 지표 — 개선 단계별
    res["pair"] = {
        "1_기본": pair_eval(reviews, gold, model, split_before, 1),
        "2_측면사전보강": pair_eval(reviews, gold, model, split_before, 2),
        "3_절나누기개선(최종)": pair_eval(reviews, gold, model, split_clauses, 2),
    }

    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(os.path.join(args.out, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
