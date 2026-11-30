"""KcELECTRA를 스팀 한국어 리뷰(긍정/부정)로 파인튜닝한다.

Colab (T4 GPU) 실행:
    python src/train_kcelectra.py --out /content/drive/MyDrive/steam_absa
"""
import argparse
import json
import math
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from data import load_steam_splits

MODEL_NAME = "beomi/KcELECTRA-base-v2022"


def main():
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train_df, valid_df, test_df = load_steam_splits()
    print(f"train {len(train_df)} / valid {len(valid_df)} / test {len(test_df)}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def to_ds(df):
        ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["text"])

    train_ds, valid_ds, test_ds = to_ds(train_df), to_ds(valid_df), to_ds(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def metrics(p):
        pred = np.argmax(p.predictions, axis=-1)
        y = p.label_ids
        return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred),
                "precision": precision_score(y, pred), "recall": recall_score(y, pred)}

    targs = TrainingArguments(
        output_dir="/content/ckpt" if os.path.isdir("/content") else "ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs * 2,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_steps=int(math.ceil(len(train_ds) / args.bs) * args.epochs * 0.06),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=valid_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()

    result = trainer.evaluate(test_ds, metric_key_prefix="test")
    print("TEST:", result)

    save_dir = os.path.join(args.out, "kcelectra")
    trainer.save_model(save_dir)
    tok.save_pretrained(save_dir)
    with open(os.path.join(args.out, "kcelectra_test.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved to", save_dir)


if __name__ == "__main__":
    main()
