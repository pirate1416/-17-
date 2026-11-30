"""스팀 한국어 리뷰 데이터 로드 + 분할 (모든 모델이 같은 분할을 쓰도록 한 곳에서 관리)."""
import os
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://raw.githubusercontent.com/bab2min/corpus/master/sentiment/steam.txt"
DATA_PATH = "steam.txt"
SEED = 42


def load_steam_splits():
    """참조 코드와 같이 중복 제거 후 학습:테스트 = 3:1로 나누고, 학습의 10%를 검증으로 뗀다."""
    if not os.path.exists(DATA_PATH):
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_table(DATA_PATH, names=["label", "text"], quoting=3)
    df = df.dropna().drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    train_full, test = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df["label"])
    train, valid = train_test_split(train_full, test_size=0.1, random_state=SEED,
                                    stratify=train_full["label"])
    return train, valid, test
