# KLUE YNAT 뉴스 제목 분야 분류 프로젝트

## 1. 과제 주제
- **태스크:** 한국어 뉴스 제목을 7개 분야(`IT과학`, `경제`, `사회`, `생활문화`, `세계`, `스포츠`, `정치`)로 분류
- **데이터 출처:** KLUE Benchmark YNAT (`klue/ynat`, Hugging Face Datasets)
- **비교 실험 설계:**
  - **Baseline A:** 다수 클래스 분류기 / TF-IDF + Logistic Regression
  - **모델 B:** 원문 공백 어절 기반 BiGRU 분류기
  - **모델 C:** 모델 B에서 **단일 요인(뉴스 말머리 제거 + 숫자 `<NUM>` 치환 + 문장부호 분리 정규화)**만 변경한 BiGRU 분류기

## 2. 실행 방법
```bash
pip install -r requirements.txt

# 1) 데이터 분할 (공식 train -> 9:1 train/valid, 공식 validation -> test)
python -m src.preprocess

# 2) 어휘 구축 (train 기준 vocab.json 생성 및 valid UNK 비율 측정)
python -m src.vocab --out vocab.json
python -m src.vocab --use_norm --out vocab_norm.json

# 3) 모델 학습 (Baseline A, 모델 B, 모델 C)
python -m src.train --mode baseline
python -m src.train --mode bigru --vocab vocab.json --ckpt checkpoints/model_B.pt
python -m src.train --mode bigru --vocab vocab_norm.json --use_norm --ckpt checkpoints/model_C.pt

# 4) 최종 test 평가 및 오류 분석 후보 추출
python -m src.evaluate

# 5) 새 입력 5개 예측 시연
python -m src.predict --ckpt checkpoints/model_C.pt
```

## 3. 주요 결과
| 모델 | 설정 / 변경 요인 | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| A1: Majority Baseline | 최빈 클래스 예측 | 0.0917 | 0.0240 |
| A2: TF-IDF + LogReg | 통계적 기준선 (어절 TF-IDF) | 0.6820 | 0.6861 |
| B: BiGRU (Raw) | 원문 공백 어절 토큰화 (UNK 31.24%) | 0.6419 | 0.6527 |
| C: BiGRU (Normalized) | 말머리·숫자`<NUM>`·문장부호 정규화 (UNK 17.88%) | **0.6849** | **0.6930** |
