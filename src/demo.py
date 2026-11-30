"""Gradio 데모: (1) 리뷰 한 줄 측면 분석 (2) 스팀 게임 리뷰 측면별 긍정 비율.

Colab:
    !pip -q install gradio
    !python src/demo.py --model /content/drive/MyDrive/steam_absa/kcelectra
"""
import argparse
import os

import gradio as gr
import pandas as pd

from absa import ASPECTS, SentimentModel, aggregate, analyze_review
from steam_reviews import load_or_fetch

EXAMPLES = [
    "그래픽은 진짜 예쁜데 프레임이 계속 떨어지고, 그래도 이 가격이면 할 만함",
    "스토리는 최고지만 한글 번역이 엉망이라 몰입이 안 됨",
    "브금 좋고 타격감 미쳤다 근데 서버가 자꾸 튕겨요",
]
GAMES = {"Hades (1145360)": 1145360, "Stardew Valley (413150)": 413150,
         "Cyberpunk 2077 (1091500)": 1091500, "Lethal Company (1966720)": 1966720}


def build(model: SentimentModel, cache_dir: str):
    def run_review(text):
        rows = analyze_review(text, model)
        if not rows:
            return pd.DataFrame(), ""
        df = pd.DataFrame([{"절": r["clause"], "측면": ", ".join(r["aspects"]) or "-",
                            "판정": r["sentiment"], "긍정 확률": r["positive_prob"]} for r in rows])
        whole = model.positive_prob([text])[0]
        summary = f"기존 방식(리뷰 전체 한 번 판정): {'긍정' if whole >= 0.5 else '부정'} ({whole:.2f})"
        return df, summary

    def run_game(game, appid_text, n):
        appid = int(appid_text) if appid_text.strip() else GAMES[game]
        reviews, src = load_or_fetch(appid, int(n), cache_dir)
        if not reviews:
            return pd.DataFrame(), f"리뷰를 가져오지 못했어요 (appid {appid})"
        stat = aggregate([r["review"] for r in reviews], model)
        df = pd.DataFrame([{"측면": a, "언급 수": stat[a]["mentions"],
                            "긍정 비율(%)": round(stat[a]["positive_ratio"] * 100, 1)}
                           for a in ASPECTS if a in stat]).sort_values("언급 수", ascending=False)
        rec = sum(r["voted_up"] for r in reviews) / len(reviews) * 100
        return df, f"리뷰 {len(reviews)}개 ({src}) · 스팀 추천 비율 {rec:.1f}% — 측면별로 쪼개 보면 아래와 같습니다"

    with gr.Blocks(title="스팀 리뷰 측면별 감정 분석") as app:
        gr.Markdown("## 스팀 리뷰 측면별 감정 분석 · 17조")
        with gr.Tab("리뷰 한 줄 분석"):
            inp = gr.Textbox(label="리뷰", lines=3, value=EXAMPLES[0])
            gr.Examples(EXAMPLES, inp)
            btn = gr.Button("분석", variant="primary")
            summary = gr.Markdown()
            table = gr.Dataframe()
            btn.click(run_review, inp, [table, summary])
        with gr.Tab("게임 리뷰 분석"):
            game = gr.Dropdown(list(GAMES), value=list(GAMES)[0], label="게임")
            appid = gr.Textbox(label="또는 스팀 appid 직접 입력 (비우면 위 선택)", value="")
            n = gr.Slider(50, 500, value=200, step=50, label="리뷰 수")
            btn2 = gr.Button("분석", variant="primary")
            info = gr.Markdown()
            plot = gr.BarPlot(x="측면", y="긍정 비율(%)", y_lim=[0, 100], height=300)
            table2 = gr.Dataframe()
            btn2.click(run_game, [game, appid, n], [table2, info]).then(lambda d: d, table2, plot)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()
    cache = args.cache or os.path.join(os.path.dirname(args.model), "review_cache")
    build(SentimentModel(args.model), cache).launch(share=True)
