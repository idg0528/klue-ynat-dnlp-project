# KLUE YNAT 한국어 뉴스 제목 분야 분류

> **실험 주제:** 숫자 정규화가 한국어 뉴스 제목 7개 분야 분류에서 어휘 미등록률과 BiGRU 성능에 미치는 영향

## 1. 프로젝트 개요

본 프로젝트는 KLUE YNAT 데이터셋의 한국어 뉴스 제목을 `IT과학`, `경제`, `사회`, `생활문화`, `세계`, `스포츠`, `정치`의 7개 분야로 분류한다. 통계적 기준선(TF-IDF + Logistic Regression)과 직접 구현한 BiGRU를 비교하고, BiGRU 입력에서 숫자 표현을 `<NUM>`으로 통일하는 정규화 정책의 영향을 평가했다.

**연구 질문**

1. 공백 기반 어휘 구축에서 숫자 정규화는 Validation 미등록 토큰(UNK) 비율을 낮추는가?
2. 동일한 BiGRU 구조에서 숫자 정규화는 Raw 입력 대비 뉴스 분야 분류 성능을 개선하는가?
3. 통계적 TF-IDF 기준선과 BiGRU의 성능은 어떤 차이를 보이며, 어떤 클래스에서 혼동이 발생하는가?

## 2. 데이터셋 및 분할

- **출처:** Hugging Face Datasets, `klue/klue` 데이터셋의 `ynat` 설정
- **태스크:** 뉴스 제목 7개 분야 다중 클래스 분류
- **공식 Train:** 45,678건
- **공식 Validation:** 9,107건
- 공식 Train을 `train/valid = 9:1`로 나누고, 공식 Validation 9,107건은 최종 Test로 사용했다.

| Split | 개수 | 용도 |
|---|---:|---|
| Train | 41,110 | Vocabulary/TF-IDF 적합 및 모델 학습 |
| Validation | 4,568 | 체크포인트 선택 및 설정 확인 |
| Test | 9,107 | 최종 성능 평가 |

| ID | 분야 | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | IT과학 | 4,711 | 524 | 554 |
| 1 | 경제 | 5,506 | 612 | 1,348 |
| 2 | 사회 | 4,620 | 513 | 3,701 |
| 3 | 생활문화 | 5,176 | 575 | 1,369 |
| 4 | 세계 | 7,488 | 832 | 835 |
| 5 | 스포츠 | 6,968 | 774 | 578 |
| 6 | 정치 | 6,641 | 738 | 722 |

**분할 관련 주의:** Test에서 사회 클래스는 3,701/9,107건(약 40.6%)으로 Train의 4,620/41,110건(약 11.2%)보다 큰 비중을 차지한다. 이와 같은 클래스 분포 차이는 Test 성능과 클래스별 지표 해석에 영향을 줄 수 있다. 본 실험은 공식 분할을 유지했으며 Test 결과를 하이퍼파라미터 선택에 사용하지 않았다.

## 3. 전처리와 Vocabulary

- Tokenization: 공백 기반 어절 토큰화
- 최소 등장 빈도: 2
- PAD ID: `0`
- UNK ID: `1`
- 최대 문장 길이: 32
- Vocabulary와 TF-IDF의 IDF는 Train 데이터에서만 적합하고 Validation/Test는 변환 및 평가에만 사용했다.
- Raw/C 모델은 전처리 방식에 맞춰 별도의 `vocab.json`, `vocab_norm.json`을 사용한다.

### 3.1 숫자 정규화

C 모델은 숫자 표현을 정규 토큰으로 바꾸는 단일 요인만 변경했다.

```text
Raw:        삼성전자 2025년 매출 1,350억원
Normalized: 삼성전자 <NUM> 년 매출 <NUM> 억원
```

실제 구현은 숫자 패턴을 `<NUM>`으로 치환하고 공백을 정리한다. 숫자 주변의 단위/접미 표현이 분리될 수 있으므로 이를 정규화 정책의 일부로 해석한다.

### 3.2 Validation UNK 통계

| 항목 | Raw | Numeric normalization |
|---|---:|---:|
| Vocabulary 크기 | 25,953 | 24,702 |
| Validation 전체 토큰 | 30,035 | 33,470 |
| UNK 토큰 수 | 9,384 | 8,525 |
| 토큰 UNK 비율 | 31.24% | 25.47% |
| UNK 포함 문장 | 4,178 | 4,017 |
| 문장 UNK 비율 | 91.46% | 87.94% |

숫자 정규화 후 토큰 UNK 비율은 5.77%p, 문장 단위 UNK 비율은 3.52%p 감소했다. 정규화 과정에서 숫자와 단위 사이에 공백을 삽입해 전체 토큰 수가 달라지므로, 비율과 함께 분모(전체 토큰 수)도 함께 제시한다.

### 3.3 문장-토큰-ID 예시

Validation 예시 중 일부:

| 문장 | 토큰 | Token IDs |
|---|---|---|
| CJ ENM에 스튜디오드래곤 지분매각 추진 조회공시 요구 | `CJ / ENM에 / 스튜디오드래곤 / 지분매각 / 추진 / 조회공시 / 요구` | `1211 / 1 / 7941 / 13016 / 71 / 2518 / 234` |
| 임종석 문재인정부서 사찰행위는 존재하지 않는다종합 | `임종석 / 문재인정부서 / 사찰행위는 / 존재하지 / 않는다종합` | `1681 / 1 / 1 / 1 / 1` |
| 박주선 북미대화가 빠른 방법 유승민 북핵제거 원칙 지켜야종합 | `박주선 / 북미대화가 / 빠른 / 방법 / 유승민 / 북핵제거 / 원칙 / 지켜야종합` | `14097 / 1 / 1535 / 2984 / 972 / 1 / 3120 / 1` |

## 4. 모델 및 실험 설계

### A1. Majority Baseline

Train에서 가장 빈도가 높은 클래스를 모든 입력에 예측하는 단순 기준선이다.

### A2. TF-IDF + Logistic Regression

공백 기반 단어 TF-IDF 특징을 사용하고 Logistic Regression으로 7개 분야를 분류한다. TF-IDF의 vocabulary/IDF 적합은 Train에 한정했다.

### B. Raw BiGRU

원문 뉴스 제목을 공백 기반으로 토큰화한다.

### C. Numeric Normalization BiGRU

B와 동일한 구조와 학습 설정을 유지하면서 숫자만 `<NUM>`으로 치환한다. 따라서 B-C 비교는 숫자 정규화 정책의 영향을 비교한다.

### BiGRU 구조 및 학습 설정

`Embedding(128) → BiGRU(hidden=128, 1 layer, bidirectional) → PAD-mask mean pooling → Dropout(0.3) → Linear(7)`

| 설정 | 값 |
|---|---:|
| Seed | 42 |
| Embedding dimension | 128 |
| Hidden dimension | 128 |
| GRU layers | 1 |
| Bidirectional | True |
| Dropout | 0.3 |
| Batch size | 64 |
| Epochs | 최대 10 |
| Learning rate | 0.001 |
| Optimizer / Loss | Adam / Cross Entropy |
| 실행 환경 | Python 3.10, PyTorch 2.14.1+cpu, CPU |

Padding은 `pack_padded_sequence`로 처리하고, mean pooling에서도 PAD 위치를 제외했다. 입력 `[3,5,7,0,0]`과 `[3,5,7]`의 평가 모드 출력이 동일한지 테스트해 Padding 불변성 검사를 통과했다.

## 5. 실험 결과

### 5.1 Validation 결과

| 모델 | Best Validation Accuracy | Best Validation Macro-F1 | 선택 Epoch |
|---|---:|---:|---:|
| A1 Majority | 0.1821 | 0.0440 | - |
| A2 TF-IDF | 0.7944 | 0.7765 | - |
| B Raw BiGRU | 0.7769 | 0.7551 | 10 |
| C Numeric BiGRU | 0.7837 | 0.7661 | 9 |

### 5.2 최종 Test 결과

| 모델 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| A1 Majority | 0.0917 | 0.0240 |
| A2 TF-IDF + Logistic Regression | **0.6820** | **0.6861** |
| B Raw BiGRU | 0.6212 | 0.6277 |
| C Numeric Normalization BiGRU | 0.6608 | 0.6624 |

B 대비 C는 Test Accuracy가 3.96%p, Macro-F1이 3.47%p 높았다. 숫자 정규화가 BiGRU 성능에 긍정적인 영향을 보였지만, C는 TF-IDF 기준선보다 Accuracy 2.12%p, Macro-F1 2.37%p 낮았다. 따라서 이번 실험에서 정규화의 효과는 확인되지만, BiGRU가 TF-IDF보다 우수하다고 결론 내릴 수는 없다.

## 6. C 모델 클래스별 Test 결과

| 분야 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| IT과학 | 0.4820 | 0.6751 | 0.5624 | 554 |
| 경제 | 0.7103 | 0.7092 | 0.7097 | 1,348 |
| 사회 | 0.7624 | 0.5680 | 0.6510 | 3,701 |
| 생활문화 | 0.6150 | 0.7012 | 0.6553 | 1,369 |
| 세계 | 0.5659 | 0.7353 | 0.6396 | 835 |
| 스포츠 | 0.7206 | 0.7941 | 0.7556 | 578 |
| 정치 | 0.5852 | 0.7659 | 0.6635 | 722 |

사회는 Precision이 0.7624로 높지만 Recall은 0.5680으로 낮다. 실제 사회 3,701건 중 2,102건만 맞았고, 생활문화 433건, 정치 290건, 경제 284건, 세계 283건, IT과학 233건으로 오분류됐다. IT과학은 Precision 0.4820, 세계는 Precision 0.5659로 낮아 다른 분야의 제목이 해당 분야로 과잉 예측되는 양상도 확인된다.

## 7. 오류 분석

Test에서 C 모델이 틀린 사례 15개를 후보로 저장하고 제목 수준의 원인 가설을 기록했다. 원인 가설은 기사 본문을 추가 확인하지 않고 제목만을 근거로 작성했다.

| 실제 → 예측 | 제목 요약 | 가능한 원인 |
|---|---|---|
| 사회 → 경제 | 무이자 융자와 이사비 | 금액·융자 표현이 금융 단서로 작용했을 가능성 |
| 사회 → IT과학 | 수소충전소 입지 규제 | 에너지 인프라 용어가 기술 단서로 작용 |
| 사회 → IT과학 | 가짜뉴스 손해배상제도 | 디지털 미디어 용어와 법·사회 논쟁의 중첩 |
| 사회 → 경제 | 복지·문화시설 운영 중단 | 운영/중단 표현이 경제적 운영 문제와 겹침 |
| 사회 → 경제 | 실업급여·채용 중단 | 고용·노동시장 어휘가 경제 범주와 중첩 |
| 사회 → 경제 | 최저임금·저임금 노동자 | 임금·비율 등 경제 지표 표현 |
| 경제 → 정치 | 부동산시장과 정부의 지역 점검 | 정부·지역명 단서와 부동산 경제 이슈의 중첩 |
| 경제 → 세계 | 수출 감소폭 변화 | 수출·국제교역 어휘가 세계 범주와 중첩 |
| 경제 → 세계 | 무역펀드 반환 조정 | 무역·고유명사 표현이 국제 이슈로 해석됐을 가능성 |
| 사회 → 세계 | 교육기관 설치 결의안 | 기관명·공식 결의 절차가 국가 단위 이슈와 유사 |
| 사회 → 경제 | 수출 회복·코로나·미중 갈등 | 복수 분야 단서 중 경제 표현이 우세했을 가능성 |
| 사회 → IT과학 | 낚시터 양심신호등 | 장치/신호등 표현이 기술 단서로 작용 |
| 사회 → 생활문화 | 화력발전소 운전기사 사망 | 서술 맥락이 생략된 압축형 제목, 교통·생활 어휘 |
| 정치 → 세계 | 남수단 지도자와 교황청 | 국제 국가·기관명이 세계 분야 단서로 작용 |
| 생활문화 → 정치 | 노동자 김동식의 이야기 | 노동자라는 단어와 인물·문화 표현의 중첩 |

현재 후보는 Test 오류 중 데이터 순서상 앞에서 추출한 사례이므로 무작위 대표 표본은 아니다. 본문 맥락을 확인하지 않은 제목 기반 해석이라는 점도 한계로 기록한다.

## 8. 새로운 입력 5개 시연

아래 결과는 학습/평가 데이터와 별도로 직접 입력한 뉴스 제목에 대한 C 모델의 예측이다. Confidence는 Softmax 출력값이며 검증된 정확도 또는 보정된 정답 확률이 아니다.

| 입력 제목(요약) | 예측 | Confidence |
|---|---|---:|
| 삼성전자 3분기 영업이익·반도체 회복 | 경제 | 0.9988 |
| 손흥민 리그 10호골·토트넘 역전승 | 스포츠 | 1.0000 |
| 여야 예산안 협상·본회의 연기 | 정치 | 0.9910 |
| 서울 아파트 전셋값 상승 | 경제 | 0.9958 |
| AI 챗봇 저작권 분쟁·미국 법원 판결 | IT과학 | 0.9144 |

5개 예측은 실행 기능 확인용이며 정답 레이블이 주어지지 않았으므로 정확도 계산에는 포함하지 않았다.

## 9. 결론 및 한계

1. 숫자 정규화는 Validation 토큰 UNK 비율을 31.24%에서 25.47%로 낮췄고, 문장 단위 UNK 비율도 91.46%에서 87.94%로 감소시켰다.
2. 숫자 정규화를 적용한 C는 Raw BiGRU B보다 Test Accuracy와 Macro-F1이 각각 3.96%p, 3.47%p 높았다.
3. TF-IDF 기준선이 최종 Test에서 가장 높은 성능을 기록했다. 따라서 단어 빈도 기반 특징이 짧은 뉴스 제목 분류에서 강력한 기준선으로 작동했다.
4. Test의 사회 클래스 비중이 Train보다 크게 높아 분포 차이가 존재한다. 클래스별 지표를 함께 해석해야 한다.
5. 한 번의 고정 seed 실험이므로 seed 변화에 대한 안정성이나 통계적 유의성은 평가하지 못했다. 숫자 정규화가 접미 표현을 분리할 수 있고, 오류 원인은 제목만으로 추정했다는 한계가 있다.

## 10. 재현 방법

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m src.preprocess
python -m src.vocab --out vocab.json
python -m src.vocab --use_norm --out vocab_norm.json

python -m src.train --mode baseline
python -m src.train --mode bigru --vocab vocab.json --ckpt checkpoints/model_B.pt
python -m src.train --mode bigru --vocab vocab_norm.json --use_norm --ckpt checkpoints/model_C.pt

python -m src.evaluate
python -m src.predict --ckpt checkpoints/model_C.pt
```

원본 데이터, 가상환경, 대용량 캐시 및 체크포인트는 저장소에 올리지 않는다. 사용자는 위 명령으로 데이터 다운로드 및 모델 재학습을 수행한다. 실행 환경의 정확한 패키지 고정이 필요하면 `pip freeze > requirements-lock.txt`로 lock 파일을 추가한다.

## 11. 저장소 구성

```text
configs/config.json
src/preprocess.py
src/vocab.py
src/models.py
src/train.py
src/evaluate.py
src/predict.py
src/utils.py
vocab.json
vocab_norm.json
outputs/data_summary.json
outputs/vocab_stats_raw.json
outputs/vocab_stats_norm.json
outputs/experiment_comparison.csv
outputs/confusion_matrix_*.csv
outputs/per_class_metrics_*.csv
outputs/error_analysis_candidates.csv
outputs/new_inputs_5_predictions.json
```

`changes.md`에는 직접 구현·수정 부분, AI 및 외부 코드 사용 내역, 실제 팀원 역할을 기재한다.


---

## 추가 실험: Seed 안정성 및 세부 성능 분석

기본 실험 이후 숫자 정규화의 효과가 특정 초기화 조건에만 나타나는지 확인하기 위해 Seed 42, 123, 2026으로 반복 학습을 진행하였다. 데이터 분할과 모델 구조, 학습 설정은 동일하게 유지하고 Seed만 변경하였다.

### 1. Seed별 Validation 성능

| Model | Seed | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Raw BiGRU | 42 | 0.7769 | 0.7551 |
| Raw BiGRU | 123 | 0.7771 | 0.7563 |
| Raw BiGRU | 2026 | 0.7745 | 0.7549 |
| Numeric BiGRU | 42 | 0.7837 | 0.7661 |
| Numeric BiGRU | 123 | 0.7855 | 0.7669 |
| Numeric BiGRU | 2026 | 0.7916 | 0.7721 |

| Model | Accuracy 평균 | Accuracy 표준편차 | Macro-F1 평균 | Macro-F1 표준편차 |
|---|---:|---:|---:|---:|
| Raw BiGRU | 0.7762 | 0.0014 | 0.7554 | 0.0008 |
| Numeric BiGRU | 0.7869 | 0.0041 | 0.7684 | 0.0033 |

세 Seed 모두 Numeric BiGRU의 Validation Macro-F1이 Raw BiGRU보다 높았다. 평균 Macro-F1은 약 1.30%p 차이가 났다. 다만 Numeric BiGRU의 표준편차가 더 크게 나타났으므로 성능 변동이 더 작아졌다고 보기는 어렵다.

이 반복 실험은 동일한 데이터 분할에서 초기화 Seed를 변경한 결과이다. 서로 다른 데이터 분할에 대한 검증이나 통계적 유의성 검정으로 해석하지 않는다. Seed 123과 2026의 결과는 Validation 비교에만 사용했으며, 최종 Test 결과는 기존 Seed 42 체크포인트 기준으로 유지하였다.

### 2. 뉴스 분야별 성능 변화

숫자 정규화가 뉴스 분야에 따라 다른 영향을 주는지 확인하기 위해 Test의 클래스별 F1을 비교하였다.

| 뉴스 분야 | Raw BiGRU F1 | Numeric BiGRU F1 | 변화 |
|---|---:|---:|---:|
| IT과학 | 58.18% | 56.24% | -1.94%p |
| 경제 | 65.77% | 70.97% | +5.20%p |
| 사회 | 58.74% | 65.10% | +6.36%p |
| 생활문화 | 64.93% | 65.53% | +0.60%p |
| 세계 | 59.31% | 63.96% | +4.65%p |
| 스포츠 | 65.48% | 75.56% | +10.08%p |
| 정치 | 66.98% | 66.35% | -0.63%p |

7개 분야 중 5개 분야에서 F1이 향상되었다. 특히 스포츠 분야의 개선 폭이 가장 컸고 사회와 경제 분야에서도 향상이 나타났다. 반면 IT과학과 정치 분야에서는 소폭 하락하였다. 따라서 숫자 정규화가 모든 분야에 동일하게 유리한 것은 아니라고 판단하였다.

### 3. 뉴스 제목 길이에 따른 성능

원문 뉴스 제목을 공백 기준으로 나누어 토큰 수를 계산하고 길이 구간별 성능을 비교하였다.

| 제목 길이 | 데이터 수 | Raw Accuracy | Numeric Accuracy | Raw Macro-F1 | Numeric Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 1~5 토큰 | 2,212 | 58.50% | 62.70% | 51.35% | 56.76% |
| 6~8 토큰 | 6,162 | 62.84% | 66.85% | 63.99% | 67.19% |
| 9~11 토큰 | 730 | 66.85% | 69.73% | 67.64% | 69.84% |
| 12개 이상 | 3 | 100.00% | 100.00% | 28.57% | 28.57% |

12개 이상 구간은 표본이 3개뿐이므로 결과를 일반화하지 않았다. 나머지 세 구간에서는 Numeric BiGRU의 Macro-F1이 Raw BiGRU보다 높게 나타났다.

### 4. 두 모델의 예측 변화

| 예측 결과 유형 | 건수 |
|---|---:|
| 두 모델 모두 정답 | 4,932 |
| Numeric BiGRU만 정답 | 1,086 |
| Raw BiGRU만 정답 | 725 |
| 두 모델 모두 오답 | 2,364 |

Numeric BiGRU가 새롭게 정답을 맞힌 사례가 1,086건, Raw BiGRU만 정답인 사례가 725건이었다. 두 모델의 정답 건수 차이는 361건이다.

### 5. 주요 오분류 유형

Numeric BiGRU의 혼동행렬에서 사회 분야를 생활문화로 예측한 사례가 433건으로 가장 많았다. 이어 사회를 정치(290건), 경제(284건), 세계(283건), IT과학(233건)으로 분류한 사례가 나타났다.

이는 뉴스 제목에서 사회적 현상과 경제·정치·문화적 맥락이 함께 나타나기 때문에 분야 간 경계가 모호할 수 있음을 보여준다. 다만 혼동행렬은 오류 유형을 보여주는 자료이며, 개별 오류의 원인을 직접 증명하는 것은 아니다.

### 6. 추가 실험 파일

- `outputs/seed_stability_results.csv`: Seed별 Validation 결과
- `outputs/seed_stability_summary.csv`: 평균 및 표준편차
- `outputs/classwise_BC_comparison.csv`: 분야별 성능 비교
- `outputs/lengthwise_BC_comparison.csv`: 제목 길이별 성능
- `outputs/BC_prediction_transition.csv`: 두 모델의 예측 변화
- `outputs/top_confusion_pairs_C.csv`: 주요 혼동 유형
- `outputs/test_predictions_B_C.csv`: Test 개별 예측 결과
- `src/analyze_results.py`: 추가 분석 코드
- `configs/config_seed123.json`, `configs/config_seed2026.json`: 반복 실험 설정

추가 분석은 기존 Test 결과를 이용한 사후 분석이며, 결과를 확인한 뒤 하이퍼파라미터를 변경하거나 모델을 재학습하는 데 사용하지 않았다.
