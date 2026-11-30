"""절 나누기 방식 비교 실험 (리뷰 단위 (측면, 감정) 쌍 채점).

관찰(개발용 리뷰 0~29): 사람 라벨에서 '~고'로 이어진 절은 15쌍 중 14쌍이 같은 감정,
'~지만'은 5쌍 중 1쌍, '근데/하지만' 등은 2쌍 중 0쌍만 같은 감정이었다.
→ '~고'(나열)는 감정이 이어지고, 대비 표현에서만 감정이 바뀐다.

  V0: 현재 방식
  V1: '~고'에서 나누지 않음
  V2: '~고'와 쉼표에서 나누지 않음
  V3: V2 + 측면이 안 잡힌 조각은 앞 조각에 붙임 (대비 지점은 넘지 않음)
      ※ 처음 구현은 대비 어미(~데, ~지만) 너머로도 붙이는 버그가 있었고, 평가용 결과를 보다가 발견해 고침

사용법
  python src/segment_eval.py texts            # 감정 판정할 조각 목록 저장 → data/segment_texts.json
  (Colab) python src/dump_probs.py --texts data/segment_texts.json --out data/segment_probs.json
  python src/segment_eval.py score dev        # 개발용 리뷰로 비교
  python src/segment_eval.py score eval       # 고른 방식만 평가용 리뷰로 한 번
"""
import collections, csv, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from absa import _CONJ, normalize_clause, tag_aspects

D = os.path.join(os.path.dirname(__file__), "..", "data")
_CONTRAST = ("근데", "그런데", "하지만", "그러나", "그래도", "다만", "반면")
_BASE = (r"(?<!근데)(?<!그런데)(?<=데),?\s+|(?<=데도),?\s+|(?<=지만),?\s+|(?<=으나),?\s+"
         r"|\s+(?=그런데|근데|하지만|그러나|그래도|다만|반면)|[.!?~\n]+\s*")
_GO = r"|(?<=[가-힣]고)[,]?\s+(?!싶|있|나서|나면|말았|계시|갑니다|보니|봤)"
_CONTRAST_END = re.compile(r"(데|데도|지만|으나)$")  # 대비 어미로 끝난 조각 뒤에는 붙이지 않는다
SPLITS = {"V0": re.compile(_BASE + _GO + r"|,\s*"), "V1": re.compile(_BASE + r"|,\s*"),
          "V2": re.compile(_BASE), "V3": re.compile(_BASE)}


def segments(review, v):
    parts = [p.strip(" ,.") for p in SPLITS[v].split(review)]
    out, carry = [], ""
    for p in parts:
        if p in _CONJ:
            carry = p + " "; continue
        if len(p) >= 2:
            out.append(carry + p)
        carry = ""
    if v == "V3":  # 측면 없는 조각은 앞 조각에 붙인다 (대비 접속사로 시작하면 붙이지 않음)
        merged = []
        for s in out:
            if merged and not tag_aspects(s, 3) and not s.startswith(_CONTRAST) and not _CONTRAST_END.search(merged[-1]):
                merged[-1] += " " + s
            else:
                merged.append(s)
        out = merged
    return out


def load():
    rows = list(csv.DictReader(open(os.path.join(D, "eval_clauses_gold.tsv"), encoding="utf-8"), delimiter="\t"))
    revs = {int(r["rid"]): r["text"] for r in csv.DictReader(open(os.path.join(D, "eval_reviews.tsv"), encoding="utf-8"), delimiter="\t")}
    gold = collections.defaultdict(set)
    for r in rows:
        rid = int(r["rid"])
        if r["gold_sentiment"] == "U":  # 판단불가 절은 리뷰에서 지운다 (기존 채점과 같은 기준)
            revs[rid] = revs[rid].replace(r["clause"], ". ")
        elif r["gold_sentiment"] in ("P", "N"):
            for a in filter(None, r["gold_aspects"].split(",")):
                gold[rid].add((a, r["gold_sentiment"]))
    return revs, gold


def score(half, v, revs, gold, probs):
    rids = [i for i in revs if (i < 30) == (half == "dev")]
    tp = fp = fn = 0
    cause = collections.Counter()
    for rid in rids:
        pred = set()
        for s in segments(revs[rid], v):
            p = probs[normalize_clause(s)]
            for a in tag_aspects(s, 3):
                pred.add((a, "P" if p >= 0.5 else "N"))
        g = gold[rid]
        tp += len(g & pred); fp += len(pred - g); fn += len(g - pred)
        pa = {a for a, _ in pred}; ga = {a for a, _ in g}
        for a, _ in g - pred: cause["감정_반대" if a in pa else "측면_놓침"] += 1
        for a, _ in pred - g: cause["없는_측면" if a not in ga else "감정_반대(쌍)"] += 1
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn)
    return {"correct": tp, "pred": tp + fp, "gold": tp + fn, "precision": round(pr, 3), "recall": round(rc, 3),
            "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0, "causes": dict(cause)}


if __name__ == "__main__":
    revs, gold = load()
    if sys.argv[1] == "texts":
        texts = sorted({normalize_clause(s) for r in revs.values() for v in SPLITS for s in segments(r, v)})
        json.dump(texts, open(os.path.join(D, "segment_texts.json"), "w"), ensure_ascii=False)
        print(len(texts), "조각")
    else:
        probs = json.load(open(os.path.join(D, "segment_probs.json")))
        for v in (sys.argv[3].split(",") if len(sys.argv) > 3 else SPLITS):
            print(v, score(sys.argv[2], v, revs, gold, probs))
