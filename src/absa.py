"""측면 기반 감정 분석 파이프라인.

리뷰 → (1) 절 분리 → (2) 키워드 사전으로 측면 태깅 → (3) 절마다 감정 분류 → (4) 측면별 집계
"""
import re
from collections import defaultdict

# (2) 측면별 키워드 사전 — 정답 라벨이 없는 측면 분류를 규칙으로 대신한다
ASPECT_KEYWORDS = {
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
ASPECTS = list(ASPECT_KEYWORDS)

# (1) 칭찬과 불만이 바뀌는 연결 어미·접속사·문장부호에서 절을 나눈다
_SPLIT = re.compile(
    r"(?<!근데)(?<!그런데)(?<=데)\s+|(?<=데도)\s+|(?<=지만)\s+|(?<=으나)\s+|(?<=[가-힣]고)[,]?\s+(?!싶|있|나서|나면|말았|계시|갑니다|보니|봤)"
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


def tag_aspects(clause: str) -> list[str]:
    """절에 걸린 측면을 모두 반환한다 (없으면 빈 리스트)."""
    return [a for a, words in ASPECT_KEYWORDS.items() if any(w in clause for w in words)]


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


def analyze_review(review: str, model: SentimentModel) -> list[dict]:
    """리뷰 하나 → [{clause, aspects, positive_prob, sentiment}, ...]"""
    clauses = split_clauses(review)
    if not clauses:
        return []
    probs = model.positive_prob(clauses)
    return [{"clause": c, "aspects": tag_aspects(c), "positive_prob": round(p, 3),
             "sentiment": "긍정" if p >= 0.5 else "부정"} for c, p in zip(clauses, probs)]


def aggregate(reviews: list[str], model: SentimentModel) -> dict:
    """여러 리뷰 → 측면별 {언급 수, 긍정 수, 긍정 비율}"""
    clauses, owners = [], []
    for r in reviews:
        for c in split_clauses(r):
            if tag_aspects(c):
                clauses.append(c)
    probs = model.positive_prob(clauses) if clauses else []
    stat = defaultdict(lambda: {"mentions": 0, "positive": 0})
    for c, p in zip(clauses, probs):
        for a in tag_aspects(c):
            stat[a]["mentions"] += 1
            stat[a]["positive"] += int(p >= 0.5)
    return {a: {**s, "positive_ratio": round(s["positive"] / s["mentions"], 3)}
            for a, s in stat.items()}
