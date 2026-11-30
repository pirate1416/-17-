"""참조 코드(위키독스 BiLSTM)를 PyTorch로 재현한 비교 기준 모델.

형태소 분석기만 Mecab 대신 설치가 쉬운 Kiwi를 쓰고, 나머지 구조는 참조 코드와 같다.
  정제(한글만) → 형태소 분석 + 불용어 제거 → 1회 등장 단어 제외 → 길이 60 패딩
  → Embedding(100) → BiLSTM(128) → Dense(1, sigmoid)

    python src/train_bilstm.py --out /content/drive/MyDrive/steam_absa
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from data import load_steam_splits

MAX_LEN = 60
STOPWORDS = {"도", "는", "다", "의", "가", "이", "은", "한", "에", "하", "고", "을", "를", "인", "듯",
             "과", "와", "네", "들", "지", "임", "게", "만", "게임", "겜", "되", "음", "면"}


def main():
    import torch
    import torch.nn as nn
    from kiwipiepy import Kiwi

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    kiwi = Kiwi()

    def tokenize(texts):
        clean = [re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣 ]", "", t) for t in texts]
        return [[tk.form for tk in toks if tk.form not in STOPWORDS] for toks in kiwi.tokenize(clean)]

    train_df, valid_df, test_df = load_steam_splits()
    tr_tok, va_tok, te_tok = (tokenize(list(d.text)) for d in (train_df, valid_df, test_df))

    cnt = Counter(w for s in tr_tok for w in s)
    vocab = {w: i + 2 for i, w in enumerate(w for w, c in cnt.items() if c >= 2)}  # 0 패딩, 1 OOV
    print("vocab size:", len(vocab) + 2)

    def encode(toks):
        x = np.zeros((len(toks), MAX_LEN), dtype=np.int64)
        for i, s in enumerate(toks):
            ids = [vocab.get(w, 1) for w in s][-MAX_LEN:]
            x[i, MAX_LEN - len(ids):] = ids  # 앞쪽 패딩 (Keras pad_sequences 기본값과 동일)
        return torch.tensor(x)

    Xtr, Xva, Xte = encode(tr_tok), encode(va_tok), encode(te_tok)
    ytr, yva, yte = (torch.tensor(d.label.values, dtype=torch.float32) for d in (train_df, valid_df, test_df))

    class BiLSTM(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.emb = nn.Embedding(n, 100, padding_idx=0)
            self.lstm = nn.LSTM(100, 128, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(256, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(self.emb(x))
            return self.fc(torch.cat([h[0], h[1]], dim=1)).squeeze(1)  # 순방향 마지막 + 역방향 첫 상태

    model = BiLSTM(len(vocab) + 2).to(dev)
    opt = torch.optim.RMSprop(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                out.append(torch.sigmoid(model(X[i:i + 1024].to(dev))).cpu())
        return torch.cat(out).numpy()

    best, best_state, wait = 0, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx].to(dev)), ytr[idx].to(dev))
            loss.backward()
            opt.step()
        acc = accuracy_score(yva.numpy(), predict(Xva) >= 0.5)
        print(f"epoch {ep + 1}: valid acc {acc:.4f}")
        if acc > best:
            best, best_state, wait = acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 4:  # 참조 코드와 같은 조기 종료(patience=4)
                break

    model.load_state_dict(best_state)
    pred = predict(Xte) >= 0.5
    y = yte.numpy()
    result = {"test_accuracy": accuracy_score(y, pred), "test_f1": f1_score(y, pred),
              "test_precision": precision_score(y, pred), "test_recall": recall_score(y, pred)}
    print("TEST:", result)
    with open(os.path.join(args.out, "bilstm_test.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
