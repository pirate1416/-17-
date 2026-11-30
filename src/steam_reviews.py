"""스팀 공개 리뷰 API로 게임의 한국어 리뷰를 받아온다 (API 키 불필요)."""
import json
import os
import urllib.parse
import urllib.request

API = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
OLD_API = "https://store.steampowered.com/appreviews/{appid}"


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_reviews(appid: int, n: int = 300) -> list[dict]:
    """최신 한국어 리뷰 n개 → [{"review": str, "voted_up": bool}, ...]"""
    out, cursor = [], "*"
    while len(out) < n:
        params = {"appid": int(appid), "filter": 1, "languages": ["koreana"], "purchase_type": 1,
                  "num_per_page": min(100, n - len(out)), "cursor": cursor}
        try:
            data = _get(API + "?" + urllib.parse.urlencode({"input_json": json.dumps(params)}))
            data = data.get("response", data)
        except Exception:  # 새 API가 막히면 예전 주소로 한 번 더 시도
            q = {"json": 1, "language": "koreana", "filter": "recent", "purchase_type": "all",
                 "num_per_page": params["num_per_page"], "cursor": cursor}
            data = _get(OLD_API.format(appid=appid) + "?" + urllib.parse.urlencode(q))
        reviews = data.get("reviews", [])
        if not reviews:
            break
        out += [{"review": r["review"], "voted_up": bool(r["voted_up"])} for r in reviews]
        if data.get("cursor") in (None, cursor):
            break
        cursor = data["cursor"]
    return out[:n]


def load_or_fetch(appid: int, n: int, cache_dir: str) -> tuple[list[dict], str]:
    """인터넷이 되면 받아서 캐시에 저장하고, 안 되면 캐시를 쓴다."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{appid}.json")
    try:
        reviews = fetch_reviews(appid, n)
        if reviews:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(reviews, f, ensure_ascii=False)
            return reviews, "실시간"
    except Exception:
        pass
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)[:n], "저장본"
    return [], "실패"
