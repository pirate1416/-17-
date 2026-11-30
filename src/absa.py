"""측면 기반 감정 분석 파이프라인.

리뷰 → (1) 절 분리 → (2) 키워드 사전으로 측면 태깅 → (3) 절마다 감정 분류 → (4) 측면별 집계
"""
import re
from collections import defaultdict

# (2) 측면별 키워드 사전 — 정답 라벨이 없는 측면 분류를 규칙으로 대신한다
# v1: 처음 만든 사전
ASPECT_KEYWORDS_V1 = {
    "그래픽": ["그래픽", "작화", "일러", "비주얼", "아트", "텍스처", "그림체", "화질", "해상도",
             "도트", "연출", "애니메이션", "모델링", "색감", "풍경", "배경"],
    "스토리": ["스토리", "엔딩", "캐릭터", "서사", "전개", "세계관", "대사", "결말", "시나리오",
             "이야기", "떡밥", "반전", "주인공", "몰입감"],
    "게임성": ["게임성", "조작", "타격감", "난이도", "밸런스", "전투", "퍼즐", "레벨디자인", "콘텐츠",
             "컨텐츠", "볼륨", "플레이타임", "노가다", "반복", "중독성", "시스템", "보스", "손맛"],
    "가격": ["가격", "할인", "가성비", "환불", "돈값", "돈이", "돈을", "돈 ", "원에", "원이면",
           "비싸", "싸게", "세일", "과금", "결제", "현질", "유료", "무료"],
    "최적화": ["최적화", "발적화", "프레임", "렉", "버그", "튕", "끊김", "끊겨", "로딩", "크래시",
            "오류", "에러", "멈춤", "멈춰", "멈추", "버벅", "프리징", "사양", "서버", "핑"],
    "사운드": ["사운드", "음악", "브금", "bgm", "BGM", "ost", "OST", "효과음", "성우", "더빙", "목소리"],
    "번역": ["번역", "한글", "자막", "현지화", "오역", "한국어", "한패", "패치"],
}

# v2: 개발용 절반(리뷰 0~29)의 오류만 보고 보강한 사전 — 평가용 절반에서 온 단어는 제외
#     (처음엔 평가용 리뷰의 단어 10개가 섞여 있었다: 팅기·리셋·플탐·점프·무기·벨런스·액션·퀘스트·만원·천원 → 제거)
_ADD = {
    "그래픽": ["디자인", "재현"],
    "게임성": ["코인", "키보드", "패드", "서브퀘", "AI", "Ai", "매칭", "봇", "키셋팅", "키세팅",
             "속도감", "슈팅", "기믹", "컨셉", "멀티", "협동", "지겨", "루즈", "맵", "스킬", "진행"],
    "가격": ["돈주고", "사기엔", "아깝", "아까운"],
    "최적화": ["실행", "초기화", "껴서", "끼는", "패치해"],
    "사운드": ["노래"],
}
_REMOVE = {"스토리": ["캐릭터", "엔딩"], "가격": ["환불", "유료"], "번역": ["패치"]}
ASPECT_KEYWORDS = {a: [w for w in ws if w not in _REMOVE.get(a, [])] + _ADD.get(a, [])
                   for a, ws in ASPECT_KEYWORDS_V1.items()}
# v3: 사람이 만든 정답(개발용 리뷰 0~29)의 오류만 보고 보강 — 평가용 리뷰는 보지 않았다
#     게임성 = 게임 자체의 재미·총평까지 포함한다는 라벨링 기준을 사전에 반영
_ADD3 = {
    "게임성": ["재미", "재밌", "재밋", "잼", "망겜", "갓겜", "명작", "플레이", "즐기", "즐겼", "게임 자체",
             "새롭", "참신", "팀짜", "슈터", "FPS", "fps", "파쿠르", "RPG", "로그라이크", "메트로바니아", "장르"],
    "가격": ["아까워", "지르는"],
}
_REMOVE3 = {"사운드": ["소리"], "가격": ["세일"]}
ASPECT_KEYWORDS_V3 = {a: [w for w in ws if w not in _REMOVE3.get(a, [])] + _ADD3.get(a, [])
                      for a, ws in ASPECT_KEYWORDS.items()}
# 데모용 사전: v3 + 평가용 리뷰에서 배운 단어. 시스템은 좋아지지만 평가용 리뷰를 봤으므로 점수 측정에는 쓰지 않는다
_ADD_DEMO = {
    "게임성": ["점프", "액션", "플탐", "벨런스", "무기", "퀘스트"],
    "가격": ["원짜리", "만원", "천원"],
    "최적화": ["팅기", "리셋"],
}
ASPECT_KEYWORDS_DEMO = {a: ws + _ADD_DEMO.get(a, []) for a, ws in ASPECT_KEYWORDS_V3.items()}
DEMO = "demo"
MERGE_MAX_LEN = 0  # 짧은 절 병합(실험 B)은 채택하지 않음: 대비 문장("예쁜데 / 떨어지고")의 감정을 뒤집는 부작용. 0 = 병합 끔

# '다이렉트'의 '렉'처럼 다른 단어 속 키워드가 잘못 걸리는 경우를 미리 지운다
_FALSE_HITS = re.compile(r"다이렉트|디렉터|디렉션")

# "8600원", "4만원" 같은 금액 표현은 정규식으로 가격에 잡는다
_PRICE_RE = re.compile(r"\d[\d,]*\s*(만\s*)?원")
ASPECTS = list(ASPECT_KEYWORDS)

# (1) 칭찬과 불만이 바뀌는 연결 어미·접속사·문장부호에서 절을 나눈다
#     '~고'(나열)에서는 나누지 않는다: 사람 라벨에서 '~고'로 이어진 절은 15쌍 중 14쌍이 같은 감정 (개발용 리뷰)
_SPLIT = re.compile(
    r"(?<!근데)(?<!그런데)(?<=데),?\s+|(?<=데도),?\s+|(?<=지만),?\s+|(?<=으나),?\s+"
    r"|\s+(?=그런데|근데|하지만|그러나|그래도|다만|반면)"
    r"|[.!?~\n]+\s*|,\s*"
)


_CONJ = {"그리고", "하지만", "그런데", "근데", "그러나", "그래도", "다만", "반면"}


def split_clauses(review: str) -> list[str]:
    parts = [p.strip(" ,.") for p in _SPLIT.split(str(review))]
    out, carry = [], ""
    for p in parts:
        if p in _CONJ:  # 접속사만 떨어져 나온 조각은 다음 절에 붙인다
            carry = p + " "
            continue
        if len(p) >= 2:
            out.append(carry + p)
        carry = ""
    return out


def tag_aspects(clause: str, version: int = 3) -> list[str]:
    """절에 걸린 측면을 모두 반환한다 (없으면 빈 리스트)."""
    kw = {1: ASPECT_KEYWORDS_V1, 2: ASPECT_KEYWORDS, 3: ASPECT_KEYWORDS_V3, DEMO: ASPECT_KEYWORDS_DEMO}[version]
    if version in (3, DEMO):
        clause = _FALSE_HITS.sub(" ", clause)
    found = [a for a, words in kw.items() if any(w in clause for w in words)]
    if version != 1 and "가격" not in found and _PRICE_RE.search(clause):
        found.append("가격")
    return found


_kiwi = None


def normalize_clause(clause: str) -> str:
    """절 끝의 연결어미(~는데, ~지만, ~고)를 종결어미 '다'로 바꿔 독립 문장으로 만든다.

    리뷰 단위로 학습한 모델은 '~는데'로 끝나는 문장을 '뒤에 반전이 온다'로 읽어 부정 쪽으로 기운다.
    예) '그래픽은 진짜 예쁜데' → '그래픽은 진짜 예쁘다'
    """
    global _kiwi
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        return clause
    if _kiwi is None:
        _kiwi = Kiwi()
    toks = _kiwi.tokenize(clause)
    i = len(toks) - 1
    while i >= 0 and toks[i].tag.startswith("S"):  # 끝의 문장부호·기호는 건너뛴다
        i -= 1
    if i < 1 or toks[i].tag != "EC":
        return clause
    try:
        return _kiwi.join([(t.form, t.tag) for t in toks[:i]] + [("다", "EF")])
    except Exception:
        return clause


class SentimentModel:
    """파인튜닝한 KcELECTRA로 문장/절의 긍정 확률을 낸다."""

    def __init__(self, model_dir: str, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def positive_prob(self, texts: list[str], batch_size: int = 64) -> list[float]:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=96,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits
            out += self.torch.softmax(logits, -1)[:, 1].tolist()
        return out


def sentiment_inputs(clauses: list[str]) -> list[str]:
    """감정 판정용 입력: 끝 어미를 정규화한다. (MERGE_MAX_LEN > 0이면 짧은 절을 다음 절과 붙임)"""
    out = []
    for i, c in enumerate(clauses):
        t = c + " " + clauses[i + 1] if len(c) <= MERGE_MAX_LEN and i + 1 < len(clauses) else c
        out.append(normalize_clause(t))
    return out


def analyze_review(review: str, model: SentimentModel, version=DEMO) -> list[dict]:
    """리뷰 하나 → [{clause, aspects, positive_prob, sentiment}, ...]"""
    clauses = split_clauses(review)
    if not clauses:
        return []
    probs = model.positive_prob(sentiment_inputs(clauses))
    return [{"clause": c, "aspects": tag_aspects(c, version), "positive_prob": round(p, 3),
             "sentiment": "긍정" if p >= 0.5 else "부정"} for c, p in zip(clauses, probs)]


def aggregate(reviews: list[str], model: SentimentModel, version=DEMO) -> dict:
    """여러 리뷰 → 측면별 {언급 수, 긍정 수, 긍정 비율}"""
    clauses, inputs = [], []
    for r in reviews:
        cs = split_clauses(r)
        for c, t in zip(cs, sentiment_inputs(cs)):
            if tag_aspects(c, version):
                clauses.append(c)
                inputs.append(t)
    probs = model.positive_prob(inputs) if inputs else []
    stat = defaultdict(lambda: {"mentions": 0, "positive": 0})
    for c, p in zip(clauses, probs):
        for a in tag_aspects(c, version):
            stat[a]["mentions"] += 1
            stat[a]["positive"] += int(p >= 0.5)
    return {a: {**s, "positive_ratio": round(s["positive"] / s["mentions"], 3)}
            for a, s in stat.items()}
