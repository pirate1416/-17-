"""맥락 추론 개선 실험 — 새로 학습하지 않고, 판정할 때 맥락을 보게 한다.

A. 애매하면 리뷰 라벨을 본다: 절의 긍정 확률이 (lo, hi) 사이면 리뷰의 추천/비추천을 따른다.
B. 잘린 조각은 옆 절과 같이 본다: max_len 글자 이하의 짧은 절은 다음 절과 붙여서 판정한다.

설정값은 개발용 리뷰(0~29)로만 고르고, 평가용 리뷰(30~59)로는 마지막에 한 번만 잰다.
    python src/context_eval.py --out /content/drive/MyDrive/steam_absa
"""
import argparse
import csv
import json
import os
from collections import defaultdict

from absa import SentimentModel, normalize_clause, tag_aspects

GOLD = os.path.join(os.path.dirname(__file__), "..", "data", "eval_clauses_gold.tsv")
BANDS = [None, (0.4, 0.6), (0.35, 0.65), (0.3, 0.7), (0.25, 0.75)]
LENS = [0, 6, 10, 14]


def sentiments(rows, model, band=None, max_len=0, cache=None):
    """rows(같은 리뷰의 절이 순서대로) → 절마다 'P'/'N'"""
    texts = []
    for i, r in enumerate(rows):
        t = r["clause"]
        nxt = rows[i + 1] if i + 1 < len(rows) and rows[i + 1]["rid"] == r["rid"] else None
        if max_len and len(t) <= max_len and nxt:
            t = t + " " + nxt["clause"]
        texts.append(normalize_clause(t))
    need = [t for t in texts if t not in cache]
    if need:
        for t, p in zip(need, model.positive_prob(need)):
            cache[t] = p
    out = []
    for r, t in zip(rows, texts):
        p = cache[t]
        if band and band[0] < p < band[1]:
            out.append("P" if r["review_label"] == "1" else "N")
        else:
            out.append("P" if p >= 0.5 else "N")
    return out


def pair_score(rows, sents):
    gold, pred = defaultdict(set), defaultdict(set)
    for r, s in zip(rows, sents):
        if r["gold_sentiment"] == "U":
            continue
        if r["gold_sentiment"] in ("P", "N"):
            for a in filter(None, r["gold_aspects"].split(",")):
                gold[r["rid"]].add((a, r["gold_sentiment"]))
        for a in tag_aspects(r["clause"], 3):
            pred[r["rid"]].add((a, s))
    tp = sum(len(gold[k] & pred[k]) for k in set(gold) | set(pred))
    fp = sum(len(pred[k] - gold[k]) for k in pred)
    fn = sum(len(gold[k] - pred[k]) for k in gold)
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0,
            "correct": tp, "pred": tp + fp, "gold": tp + fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(GOLD, encoding="utf-8"), delimiter="\t"))
    rows.sort(key=lambda r: int(r["cid"]))
    dev = [r for r in rows if int(r["rid"]) < 30]
    test = [r for r in rows if int(r["rid"]) >= 30]
    model = SentimentModel(os.path.join(args.out, "kcelectra"))
    cache = {}

    # 1) 개발용 리뷰로 설정 고르기
    grid = {}
    for band in BANDS:
        for ln in LENS:
            grid[(band, ln)] = pair_score(dev, sentiments(dev, model, band, ln, cache))["f1"]
    best_a = max(BANDS, key=lambda b: (grid[(b, 0)], b is None))           # A만
    best_b = max(LENS, key=lambda l: (grid[(None, l)], l == 0))            # B만
    best_ab = max(grid, key=lambda k: (grid[k], k[0] is None, k[1] == 0))  # A+B
    print("개발용 F1:")
    for (band, ln), f in sorted(grid.items(), key=lambda x: -x[1])[:8]:
        print(f"  band={band} len={ln}: {f}")
    print("선택 — A:", best_a, " B:", best_b, " A+B:", best_ab)

    # 2) 평가용 리뷰로 한 번만 재기
    res = {
        "기존(v3)": pair_score(test, sentiments(test, model, None, 0, cache)),
        f"A 리뷰라벨 보조 {best_a}": pair_score(test, sentiments(test, model, best_a, 0, cache)),
        f"B 짧은 절 병합 len<={best_b}": pair_score(test, sentiments(test, model, None, best_b, cache)),
        f"A+B {best_ab}": pair_score(test, sentiments(test, model, best_ab[0], best_ab[1], cache)),
    }
    print("\n평가용 결과:")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(os.path.join(args.out, "context_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"dev_grid": {str(k): v for k, v in grid.items()}, "test": res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
