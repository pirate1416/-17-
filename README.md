# 스팀 리뷰 측면별 감정 분석 (Aspect-Based Sentiment Analysis)

> 자연어처리 미니프로젝트 · 17조 (김주왕) · 중간 발표 2026.10.13 · 최종 발표 2026.12.01
> 주제: "내부를 이해하고 하나를 바꾸어 보자"

## 1. 문제 정의

기존 게임 리뷰 감성 분석은 리뷰 전체를 **긍정 / 부정 하나**로만 판정한다.
하지만 실제 리뷰에는 칭찬과 불만이 섞여 있다.

> "그래픽은 진짜 예쁜데 최적화가 최악이라 환불했습니다" → 기존 판정: 부정 (1개)

개발사·마케터가 시장 분석에서 알고 싶은 것은 **무엇이 좋고 무엇이 문제인지**다.
이번 프로젝트는 리뷰를 측면(그래픽 · 스토리 · 게임성 · 가격 · 최적화 · 사운드 · 번역)별로 나누어
측면마다 긍정/부정을 판정하는 것을 목표로 한다.

## 2. 데이터셋

| 항목 | 내용 |
|---|---|
| 이름 | 스팀 한국어 리뷰 감성 코퍼스 |
| 출처 | [bab2min/corpus](https://github.com/bab2min/corpus/tree/master/sentiment) (`sentiment/steam.txt`) |
| 규모 | 100,000건 (중복 제거 후 99,892건) |
| 형식 | `라벨 \t 리뷰` (헤더 없음) |
| 라벨 | 1 = 긍정, 0 = 부정, 약 50:50 균형 |
| 길이 | 형태소 기준 평균 약 15, 최대 64 |
| 한계 | 리뷰 전체 단위 라벨만 존재, **측면 라벨 없음** |

## 3. 참조 코드 분석

- 원본: 위키독스 「딥 러닝을 이용한 자연어 처리 입문」 [10-08 BiLSTM으로 한국어 스팀 리뷰 감성 분류하기](https://wikidocs.net/94748)

처리 흐름:

1. **정제**: 정규식으로 한글과 공백만 남김
2. **형태소 분석**: Mecab으로 토큰화 후 불용어 제거
3. **정수 인코딩**: 1회만 등장한 단어 제외 (원본 기준 단어 집합 18,941개)
4. **패딩**: 길이 60으로 통일 (학습 리뷰의 99.99% 보존)
5. **모델**: Embedding(100) → Bidirectional LSTM(128) → Dense(1, sigmoid)
6. **결과**: 원본 기준 테스트 정확도 **78.93%**

핵심 한계: 출력이 리뷰당 **긍정 확률 하나**뿐이라, 리뷰 안의 여러 측면을 구분할 수 없다.

## 4. 사용한 NLP 모델의 원리

자세한 내용은 [`docs/model_principles.md`](docs/model_principles.md) 참고.

- **BiLSTM (참조 코드)**: LSTM 두 개를 반대 방향으로 돌려 앞뒤 문맥을 모두 반영. 분류 시 순방향 마지막 은닉 상태와 역방향 첫 은닉 상태를 결합.
- **KcELECTRA (구현에 사용한 모델)**: 생성기가 일부 토큰을 바꿔치기하면 판별기가 각 토큰의 원본/교체 여부를 맞히는 방식(Replaced Token Detection)으로 사전학습. 뉴스 댓글 약 17GB로 학습되어 구어체·신조어에 강함. NSMC 정확도 91.97% (v2022).

## 5. 기존 구현 vs 추가한 내용

| 구분 | 기존 (참조 코드) | 추가 (이번 프로젝트) |
|---|---|---|
| 분석 단위 | 리뷰 전체 1개 | 리뷰 속 문장·측면별 |
| 출력 | 긍정 / 부정 | 측면 × 긍정 / 부정 |
| 모델 | BiLSTM | KcELECTRA 파인튜닝 |
| 답하는 질문 | 평가가 좋은가? | 무엇이 좋고 무엇이 문제인가? |

## 6. 구현

| 단계 | 내용 | 코드 |
|---|---|---|
| 감정 분류 모델 | KcELECTRA-base-v2022 파인튜닝 (max_len 96, batch 64, lr 5e-5, 2 epoch, Colab T4 약 7분) | `src/train_kcelectra.py` |
| 비교 기준 | 참조 코드 BiLSTM을 PyTorch로 재현 (형태소 분석기만 Kiwi) | `src/train_bilstm.py` |
| ① 절 분리 | "~데", "~지만", "~으나", "~고" 뒤 · "근데", "하지만" 앞 · 문장부호에서 분리 | `src/absa.py` |
| ② 측면 태깅 | 7개 측면 키워드 사전 (v1 → 개발용 정답 오류만 보고 보강한 v2) + 금액 정규식 | `src/absa.py` |
| ③ 감정 분류 | 절 끝 연결어미를 종결어미로 정규화("예쁜데"→"예쁘다", Kiwi) 후 KcELECTRA로 판정 | `src/absa.py` |
| ④ 측면별 집계 | 게임 리뷰를 모아 측면별 언급 수 · 긍정 비율 | `src/absa.py` |
| 리뷰 수집 | Steam Web API `IUserReviewsService/GetAppReviews` (키 불필요) | `src/steam_reviews.py` |
| 데모 | Gradio: 리뷰 한 줄 분석 / 게임 리뷰 측면별 긍정 비율 | `src/demo.py`, `demo.ipynb` |

## 7. 평가 결과 (`src/evaluate.py`)

**① 리뷰 감정 분류** (같은 테스트셋 24,974건)

| 모델 | 정확도 | 정밀도 | 재현율 | F1 |
|---|---|---|---|---|
| BiLSTM (참조 코드 재현, 원본 보고치 78.93%) | 0.787 | 0.793 | 0.776 | 0.784 |
| **KcELECTRA (파인튜닝)** | **0.855** | **0.864** | **0.843** | **0.853** |

**② 측면 태깅** (정답 절 213개 중 평가용 97개, micro 평균)

| 사전 | 정밀도 | 재현율 | F1 |
|---|---|---|---|
| v1 | 0.900 | 0.443 | 0.593 |
| **v2** | 0.844 | **0.623** | **0.717** |

**③ 절 단위 감정** (측면이 있고 긍정/부정이 분명한 정답 절 100개)

| 방식 | 정확도 |
|---|---|
| 리뷰 전체 라벨을 그대로 사용 | 0.69 |
| KcELECTRA로 절마다 판정 | 0.80 |
| **+ 절 끝 어미 정규화** | **0.82** |

측면 절의 31%는 리뷰 전체 라벨과 감정이 반대였다.

**평가용 정답**: 테스트셋에서 40자 이상 리뷰 60개 → 절 213개를 LLM(Claude)으로 측면·감정 라벨링, 무작위 30개를 사람이 검수 (`data/eval_clauses_gold.tsv`). 리뷰 0~29번(절 116개)은 사전 보강용, 30~59번(절 97개)은 평가용.

## 8. 실행 방법

Colab에서 [`demo.ipynb`](demo.ipynb)를 열어 순서대로 실행한다. 학습부터 재현하려면:

```
pip install transformers datasets scikit-learn kiwipiepy gradio
python src/train_kcelectra.py --out outputs
python src/train_bilstm.py --out outputs
python src/evaluate.py --out outputs
python src/demo.py --model outputs/kcelectra
```

## 9. 참고 자료

- 데이터셋: https://github.com/bab2min/corpus
- 참조 코드: https://wikidocs.net/94748
- KcELECTRA: https://github.com/Beomi/KcELECTRA , https://huggingface.co/beomi/KcELECTRA-base-v2022
- Clark et al., *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*, ICLR 2020
