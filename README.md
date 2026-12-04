<div align="center">

# KLUE YNAT
## Korean News Headline Classification

**한국어 뉴스 제목 분야 분류 및 숫자 정규화 효과 분석**

숫자 정규화가 한국어 뉴스 제목의 어휘 미등록률과 BiGRU 분류 성능에 미치는 영향

<br>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![NLP](https://img.shields.io/badge/Domain-NLP-16A34A?style=for-the-badge)
![BiGRU](https://img.shields.io/badge/Model-BiGRU-7C3AED?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-KLUE%20YNAT-2563EB?style=for-the-badge)

<br>

| Final Test Accuracy | Final Test Macro-F1 | Total Samples | Categories |
|:---:|:---:|:---:|:---:|
| **66.08%** | **0.6624** | **54,785** | **7** |

**Best deep-learning model: Numeric Normalization BiGRU**

<br>

[Project Overview](#-1-project-overview) ·
[Dataset](#-2-dataset) ·
[Model](#-4-model-architecture) ·
[Experiments](#-5-experiments) ·
[Results](#-6-final-results) ·
[Reproduction](#-10-reproduction)

</div>

---

# 1. Project Overview

본 프로젝트는 KLUE YNAT 데이터셋을 활용하여 한국어 뉴스 제목을 7개 분야로 자동 분류하는 자연어 처리 프로젝트이다.

통계적 분류 모델인 TF-IDF + Logistic Regression을 기준선으로 설정하고, 직접 구현한 BiGRU 모델과 비교하였다.

특히 숫자 표현을 공통 토큰인 `<NUM>`으로 치환하는 정규화 정책을 적용하여 미등록 토큰(UNK) 비율과 뉴스 분야 분류 성능이 어떻게 달라지는지 분석하였다.

## Research Questions

1. 숫자 정규화는 Validation 데이터의 UNK 비율을 감소시키는가?
2. 동일한 BiGRU 구조에서 숫자 정규화를 적용하면 분류 성능이 개선되는가?
3. TF-IDF와 BiGRU는 뉴스 분야별로 어떤 성능 차이를 보이는가?
4. 숫자 정규화의 효과는 서로 다른 초기화 Seed에서도 유지되는가?

## Key Findings

| 분석 항목 | 결과 |
|:---|:---|
| Raw UNK 비율 | 31.24% |
| Numeric UNK 비율 | 25.47% |
| UNK 비율 감소 | 5.77%p |
| Raw BiGRU Test Macro-F1 | 0.6277 |
| Numeric BiGRU Test Macro-F1 | 0.6624 |
| B 대비 Macro-F1 개선 | +3.47%p |
| Seed 반복 실험 | 42 / 123 / 2026 |

> 숫자 정규화는 BiGRU의 분류 성능을 개선했지만, 최종 Test에서는 TF-IDF 모델이 가장 높은 성능을 기록했다.

---

# 2. Dataset

## 2.1 KLUE YNAT

| 항목 | 내용 |
|:---|:---|
| Dataset | KLUE YNAT |
| Source | Hugging Face Datasets |
| Dataset ID | `klue/klue` |
| Configuration | `ynat` |
| Task | Korean News Topic Classification |
| Classes | 7 |
| Total Samples | 54,785 |

데이터셋은 Hugging Face Datasets에서 불러왔다.

- Dataset: [KLUE YNAT](https://huggingface.co/datasets/klue/klue)
- Project: [KLUE Benchmark](https://klue-benchmark.com/)

## 2.2 News Categories

| ID | 분야 | 주요 주제 |
|:---:|:---|:---|
| 0 |  IT과학 | AI, 반도체, 기술 |
| 1 |  경제 | 주식, 금융, 기업 |
| 2 |  사회 | 사회 이슈, 정책, 생활 |
| 3 |  생활문화 | 문화, 예술, 생활 |
| 4 |  세계 | 국제, 외교, 해외 |
| 5 |  스포츠 | 축구, 야구, 배구 |
| 6 |  정치 | 국회, 정부, 선거 |

## 2.3 Data Split

공식 Train 데이터를 9:1 비율로 다시 분리하여 학습과 Validation에 사용하였고, 공식 Validation 9,107건은 최종 Test로 사용하였다.

| Split | Samples | Purpose |
|:---|---:|:---|
| Train | 41,110 | Vocabulary 구축 및 모델 학습 |
| Validation | 4,568 | 체크포인트 선택 및 설정 확인 |
| Test | 9,107 | 최종 성능 평가 |
| **Total** | **54,785** | |

### Class Distribution

| 분야 | Train | Validation | Test | Test 비율 |
|:---|---:|---:|---:|---:|
| IT과학 | 4,711 | 524 | 554 | 6.1% |
| 경제 | 5,506 | 612 | 1,348 | 14.8% |
| 사회 | 4,620 | 513 | 3,701 | 40.6% |
| 생활문화 | 5,176 | 575 | 1,369 | 15.0% |
| 세계 | 7,488 | 832 | 835 | 9.2% |
| 스포츠 | 6,968 | 774 | 578 | 6.3% |
| 정치 | 6,641 | 738 | 722 | 7.9% |

### Data Split Audit

Train, Validation, Test 사이의 제목 중복을 확인하였다.

| 비교 | 동일 제목 | 변형 후보 |
|:---|---:|---:|
| Train vs Validation | 0 | 7 |
| Train vs Test | 0 | 0 |
| Validation vs Test | 0 | 0 |

Train과 Validation 사이의 제목 변형 후보 7건은 원본 GUID와 URL, 발행 시각을 추가 확인하였다. 14개 원본 레코드의 GUID와 URL이 서로 달랐으므로 동일 기사라고 단정하지 않고 별도 뉴스 레코드로 유지하였다.

자세한 내용은 다음 파일에서 확인할 수 있다.

- [Split Audit](outputs/split_overlap_audit.md)
- [Overlap Summary](outputs/split_overlap_summary.csv)
- [Original Source Identity](outputs/source_identity_check.csv)

> Test에서 사회 분야의 비율은 40.6%로 Train의 11.2%보다 높다. 공식 분할을 유지하였으며, 이 차이는 Test 결과를 해석할 때 고려해야 할 데이터셋의 한계이다.

---

# 3. Preprocessing & Vocabulary

## 3.1 Tokenization

뉴스 제목을 공백을 기준으로 분리하는 어절 단위 토큰화를 사용하였다.

| 설정 | 값 |
|:---|:---|
| Tokenization | Whitespace-based |
| Minimum Frequency | 2 |
| PAD ID | 0 |
| UNK ID | 1 |
| Maximum Length | 32 |
| Vocabulary Construction | Train only |

Vocabulary와 TF-IDF의 IDF는 Train 데이터에서만 적합하였다. Validation과 Test는 만들어진 어휘와 특징 공간을 이용해 변환하였다.

## 3.2 Numeric Normalization

이번 실험에서 변경한 전처리 요인은 숫자 정규화 하나이다.

Raw 입력의 숫자 표현을 공통 토큰 `<NUM>`으로 바꾸어 숫자의 종류에 상관없이 공통 표현을 학습하도록 하였다.

| 구분 | 입력 예시 |
|:---|:---|
| Raw | 삼성전자 2025년 매출 1,350억원 |
| Normalized | 삼성전자 `<NUM>` 년 매출 `<NUM>` 억원 |

정규화 예시:

```python
text = re.sub(
    r"\d+(?:[.,]\d+)?",
    " <NUM> ",
    text
)
```

B와 C는 숫자 정규화 여부만 다르게 구성하였으며, BiGRU의 구조와 학습 설정은 동일하게 유지하였다.

## 3.3 Vocabulary Statistics

| 항목 | Raw | Numeric | 변화 |
|:---|---:|---:|---:|
| Vocabulary Size | 25,953 | 24,702 | -1,251 |
| Validation Tokens | 30,035 | 33,470 | +3,435 |
| UNK Tokens | 9,384 | 8,525 | -859 |
| Token UNK Ratio | 31.24% | 25.47% | -5.77%p |
| Sentences with UNK | 4,178 | 4,017 | -161 |
| Sentence UNK Ratio | 91.46% | 87.94% | -3.52%p |

숫자 정규화 적용 후 UNK 토큰 수와 UNK 비율이 감소하였다.

정규화 과정에서 숫자와 단위가 분리될 수 있어 전체 토큰 수가 달라진다는 점도 함께 고려하였다.

## 3.4 Vocabulary Example

| Sentence | Token IDs |
|:---|:---|
| CJ ENM에 스튜디오드래곤 지분매각 추진 조회공시 요구 | `1211 / 1 / 7941 / 13016 / 71 / 2518 / 234` |
| 임종석 문재인정부서 사찰행위는 존재하지 않는다종합 | `1681 / 1 / 1 / 1 / 1` |
| 박주선 북미대화가 빠른 방법 유승민 북핵제거 원칙 지켜야종합 | `14097 / 1 / 1535 / 2984 / 972 / 1 / 3120 / 1` |

- Raw Vocabulary: `vocab.json`
- Normalized Vocabulary: `vocab_norm.json`

---

# 4. Model Architecture

## 4.1 Model Comparison

| Model | Description |
|:---|:---|
| A1 | Majority Baseline |
| A2 | TF-IDF + Logistic Regression |
| B | Raw BiGRU |
| C | Numeric Normalization BiGRU |

### A1. Majority Baseline

Train에서 가장 빈도가 높은 클래스를 모든 뉴스 제목에 예측하는 단순 기준선이다.

### A2. TF-IDF + Logistic Regression

공백 기반 어절의 TF-IDF 특징을 추출하고 Logistic Regression으로 분류한다. TF-IDF의 Vocabulary와 IDF는 Train에서만 적합하였다.

### B. Raw BiGRU

원본 뉴스 제목을 공백 기준으로 토큰화하여 학습하는 양방향 GRU 모델이다.

### C. Numeric Normalization BiGRU

B와 동일한 모델 구조를 사용하되 숫자 표현만 `<NUM>`으로 치환한다.

## 4.2 BiGRU Architecture

```mermaid
flowchart TD
    A["News Title"]
    B["Whitespace Tokenization"]
    C["Vocabulary Encoding"]
    D["Embedding Layer (128)"]
    E["Bidirectional GRU (128)"]
    F["PAD-mask Mean Pooling"]
    G["Dropout (0.3)"]
    H["Linear Layer (7 Classes)"]
    I["News Category Prediction"]

    A --> B --> C --> D --> E --> F --> G --> H --> I
```

## 4.3 Direct Implementation

직접 구현하거나 수정한 주요 부분은 다음과 같다.

1. Train 데이터만을 활용한 Vocabulary 구축
2. PAD 및 UNK 토큰 처리
3. Numeric Normalization 함수 구현
4. BiGRU 기반 문장 표현 학습
5. `pack_padded_sequence`를 이용한 Padding 처리
6. Masked Mean Pooling 구현
7. Validation Macro-F1 기반 체크포인트 저장
8. 모델 저장 및 불러오기
9. 새로운 뉴스 제목 예측 기능
10. 클래스별 성능 및 오류 분석 기능

### Padding Handling

BiGRU의 역방향 처리에서 PAD 토큰이 영향을 주지 않도록 Packed Sequence를 적용하였다.

```python
packed = nn.utils.rnn.pack_padded_sequence(
    emb,
    lengths,
    batch_first=True,
    enforce_sorted=False
)
```

또한 Mean Pooling에서 PAD 위치를 제외하도록 구현하였다.

입력 `[3, 5, 7, 0, 0]`과 `[3, 5, 7]`의 평가 모드 출력을 비교하여 Padding 불변성 테스트를 통과하였다.

## 4.4 Training Configuration

| Parameter | Value |
|:---|:---|
| Seed | 42 |
| Embedding Dimension | 128 |
| Hidden Dimension | 128 |
| GRU Layers | 1 |
| Bidirectional | True |
| Dropout | 0.3 |
| Batch Size | 64 |
| Epochs | 10 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss | Cross Entropy |

---

# 5. Experiments

## 5.1 Validation Results

| Model | Accuracy | Macro-F1 | Best Epoch |
|:---|---:|---:|---:|
| A1 Majority | 0.1821 | 0.0440 | - |
| A2 TF-IDF | **0.7944** | **0.7765** | - |
| B Raw BiGRU | 0.7769 | 0.7551 | 10 |
| C Numeric BiGRU | 0.7837 | 0.7661 | 9 |

Validation Macro-F1을 기준으로 B와 C의 최적 체크포인트를 선택하였다.

## 5.2 Test Results

| Model | Test Accuracy | Test Macro-F1 |
|:---|---:|---:|
| A1 Majority | 0.0917 | 0.0240 |
| A2 TF-IDF + Logistic Regression | **0.6820** | **0.6861** |
| B Raw BiGRU | 0.6212 | 0.6277 |
| C Numeric Normalization BiGRU | 0.6608 | 0.6624 |

### B vs C

| Metric | Raw BiGRU | Numeric BiGRU | Improvement |
|:---|---:|---:|---:|
| Accuracy | 62.12% | 66.08% | +3.96%p |
| Macro-F1 | 62.77% | 66.24% | +3.47%p |

숫자 정규화를 적용한 C 모델은 B 모델보다 높은 Test Accuracy와 Macro-F1을 기록하였다.

다만 TF-IDF 기준선보다 성능이 낮았으므로, 이번 실험에서 숫자 정규화가 BiGRU에 긍정적인 영향을 주었지만 BiGRU가 TF-IDF보다 우수하다고 결론 내릴 수는 없다.

---

# 6. Detailed Analysis

## 6.1 Class-wise Performance

C Numeric BiGRU의 클래스별 Test 성능은 다음과 같다.

| Category | Precision | Recall | F1 | Support |
|:---|---:|---:|---:|---:|
| IT과학 | 0.4820 | 0.6751 | 0.5624 | 554 |
| 경제 | 0.7103 | 0.7092 | 0.7097 | 1,348 |
| 사회 | 0.7624 | 0.5680 | 0.6510 | 3,701 |
| 생활문화 | 0.6150 | 0.7012 | 0.6553 | 1,369 |
| 세계 | 0.5659 | 0.7353 | 0.6396 | 835 |
| 스포츠 | 0.7206 | 0.7941 | 0.7556 | 578 |
| 정치 | 0.5852 | 0.7659 | 0.6635 | 722 |

사회 클래스는 Precision에 비해 Recall이 낮았다. 실제 사회 뉴스 중 일부가 경제, 생활문화, 정치 등으로 분류되는 현상이 관찰되었다.

## 6.2 B/C Class-wise F1 Comparison

| Category | B F1 | C F1 | Change |
|:---|---:|---:|---:|
| IT과학 | 58.18% | 56.24% | -1.94%p |
| 경제 | 65.77% | 70.97% | +5.20%p |
| 사회 | 58.74% | 65.10% | +6.36%p |
| 생활문화 | 64.93% | 65.53% | +0.60%p |
| 세계 | 59.31% | 63.96% | +4.65%p |
| 스포츠 | 65.48% | 75.56% | +10.08%p |
| 정치 | 66.98% | 66.35% | -0.63%p |

7개 분야 중 5개 분야에서 F1이 향상되었다.

특히 스포츠, 사회, 경제 분야에서 개선 폭이 컸다. 반면 IT과학과 정치에서는 소폭 하락하였다. 따라서 숫자 정규화의 효과는 클래스에 따라 다르게 나타났다.

## 6.3 Seed Stability Experiment

초기화에 따른 결과 변화를 확인하기 위해 Seed 42, 123, 2026으로 반복 학습하였다.

### Validation Macro-F1

| Seed | B Raw | C Numeric |
|---:|---:|---:|
| 42 | 0.7551 | 0.7661 |
| 123 | 0.7563 | 0.7669 |
| 2026 | 0.7549 | 0.7721 |
| **Mean** | **0.7554** | **0.7684** |
| **Std** | **0.0008** | **0.0033** |

| Metric | B Raw | C Numeric |
|:---|---:|---:|
| Accuracy Mean | 0.7762 | 0.7869 |
| Accuracy Std | 0.0014 | 0.0041 |
| Macro-F1 Mean | 0.7554 | 0.7684 |
| Macro-F1 Std | 0.0008 | 0.0033 |

세 Seed 모두 C의 Validation Macro-F1이 B보다 높았다.

이는 숫자 정규화의 개선 방향이 특정 초기화 한 번에만 나타난 결과는 아닐 가능성을 보여준다.

다만 반복 실험은 동일한 데이터 분할에서 Seed만 변경한 것이므로, 서로 다른 데이터 분할에 대한 일반화나 통계적 유의성을 증명하는 결과는 아니다.

Seed 123과 2026의 실험은 Validation 안정성 확인에만 사용하였으며 최종 Test 결과를 다시 선택하는 데 사용하지 않았다.

## 6.4 Title Length Analysis

원문 제목을 공백 기준으로 나누어 길이별 성능을 비교하였다.

| Title Length | Samples | B Macro-F1 | C Macro-F1 |
|:---|---:|---:|---:|
| 1~5 Tokens | 2,212 | 51.35% | 56.76% |
| 6~8 Tokens | 6,162 | 63.99% | 67.19% |
| 9~11 Tokens | 730 | 67.64% | 69.84% |
| 12+ Tokens | 3 | 28.57% | 28.57% |

12개 이상 구간은 표본이 3개뿐이므로 일반화된 해석에서 제외하였다.

나머지 세 구간에서는 모두 C 모델이 높은 Macro-F1을 기록하였다.

## 6.5 Prediction Transition

두 BiGRU 모델의 Test 예측 결과를 비교하였다.

| Prediction Type | Count |
|:---|---:|
| Both Correct | 4,932 |
| C Only Correct | 1,086 |
| B Only Correct | 725 |
| Both Incorrect | 2,364 |

C 모델이 새롭게 정답을 맞힌 사례는 1,086건이고, B 모델만 정답을 맞힌 사례는 725건이었다.

따라서 두 모델의 정답 건수 차이는 361건이다.

## 6.6 Major Confusion Patterns

C 모델의 주요 혼동 사례는 다음과 같다.

| True Label | Predicted Label | Count |
|:---|:---|---:|
| 사회 | 생활문화 | 433 |
| 사회 | 정치 | 290 |
| 사회 | 경제 | 284 |
| 사회 | 세계 | 283 |
| 사회 | IT과학 | 233 |
| 경제 | 사회 | 195 |
| 생활문화 | 사회 | 193 |
| 정치 | 사회 | 89 |
| 경제 | IT과학 | 81 |
| 사회 | 스포츠 | 76 |

사회 분야의 뉴스가 여러 분야로 분산되어 오분류되는 양상이 가장 두드러졌다.

---

# 7. Error Analysis

Test 데이터에서 C 모델의 오분류 사례 15개를 추출하고, 실제 정답 및 예측 분야와 제목을 바탕으로 가능한 오류 원인을 기록하였다.

| 정답 → 예측 | 뉴스 제목 | 가능한 원인 |
|:---|:---|:---|
| 사회 → 경제 | 5억원 무이자 융자와 이사비 | 금융 관련 표현과 사회적 지원 문제의 중첩 |
| 사회 → IT과학 | 수소충전소 입지 규제 | 에너지 인프라 용어 |
| 사회 → IT과학 | 가짜뉴스 징벌적 손해배상제도 | 디지털 미디어와 법·제도 표현 |
| 사회 → 경제 | 경로당·어린이집 운영 중단 | 운영 관련 표현 |
| 사회 → 경제 | 실업급여 신청 및 채용 중단 | 노동시장과 경제 어휘 |
| 사회 → 경제 | 최저임금 및 저임금 노동자 | 임금·통계 표현 |
| 경제 → 정치 | 부동산시장과 정부의 지역 점검 | 정부 관련 표현 |
| 경제 → 세계 | 수출 감소폭 변화 | 국제 교역 관련 표현 |
| 경제 → 세계 | 무역펀드 반환 조정 | 무역·금융 어휘 |
| 사회 → 세계 | 국가교육위 설치 결의안 | 기관명과 행정 절차 |
| 사회 → 경제 | 수출 회복 및 미중 갈등 | 복수 분야 단서 혼재 |
| 사회 → IT과학 | 낚시터 양심신호등 | 장치·시스템 관련 표현 |
| 사회 → 생활문화 | 발전소 운전기사 사망 | 사건 맥락이 생략된 제목 |
| 정치 → 세계 | 남수단 대통령과 교황청 | 국제 국가 및 기관명 |
| 생활문화 → 정치 | 노동자 김동식의 이야기 | 노동 관련 어휘와 문화 콘텐츠 |

오류 원인은 기사 본문을 확인한 확정적인 설명이 아니라 뉴스 제목과 모델의 예측을 바탕으로 한 가설이다.

상세 오류 사례는 다음 파일에서 확인할 수 있다.

`outputs/error_analysis_candidates.csv`

---

# 8. New Input Demonstration

학습 및 평가 데이터에 포함되지 않은 새로운 뉴스 제목 5개를 입력하여 분류 기능을 확인하였다.

| News Headline | Prediction | Confidence |
|:---|:---|---:|
| 삼성전자 3분기 영업이익 및 반도체 회복 | 경제 | 0.9988 |
| 손흥민 리그 10호골 및 토트넘 역전승 | 스포츠 | 1.0000 |
| 여야 예산안 협상 및 본회의 연기 | 정치 | 0.9910 |
| 서울 아파트 전셋값 상승 | 경제 | 0.9958 |
| AI 챗봇 저작권 분쟁 및 미국 법원 판결 | IT과학 | 0.9144 |

Confidence는 Softmax 출력값이며 실제 예측 정확도나 보정된 정답 확률을 의미하지 않는다.

새로운 입력 5개는 기능 시연용이며 Test 점수 계산에는 포함하지 않았다.

---

# 9. Conclusion & Limitations

## Conclusion

이번 프로젝트에서는 한국어 뉴스 제목을 7개 분야로 분류하는 모델을 구현하고 숫자 정규화가 어휘 구축과 분류 성능에 미치는 영향을 분석하였다.

주요 결과는 다음과 같다.

1. 숫자 정규화 적용 후 Validation 토큰 UNK 비율이 31.24%에서 25.47%로 감소하였다.
2. Numeric BiGRU의 Test Macro-F1은 Raw BiGRU보다 3.47%p 높았다.
3. 세 개의 Seed 반복 실험에서 Numeric BiGRU의 Validation Macro-F1이 모두 높게 나타났다.
4. 숫자 정규화 효과는 뉴스 분야별로 다르게 나타났다.
5. TF-IDF 기준선이 최종 Test에서 가장 높은 성능을 기록하였다.

## Limitations

- Train과 Test의 클래스 분포 차이가 존재한다.
- 숫자 정규화가 모든 뉴스 분야에서 성능을 개선하지는 않았다.
- 세 개의 Seed 실험은 동일 데이터 분할을 사용하였다.
- 제목만으로 뉴스 분야를 판단하기 어려운 사례가 존재한다.
- 오류 원인은 기사 본문을 추가 확인하지 않은 제목 기반 가설이다.
- TF-IDF와 BiGRU의 표현 방식 및 학습 특성 차이를 추가적으로 분석할 필요가 있다.

---

# 10. Reproduction

## Requirements

- Python 3.10
- PyTorch 2.14.1+cpu
- pandas
- scikit-learn
- Hugging Face Datasets

## Installation

```powershell
git clone https://github.com/idg0528/klue-ynat-dnlp-project.git

cd klue-ynat-dnlp-project

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt
```

## Data Preparation

```powershell
python -m src.preprocess
```

## Vocabulary Construction

```powershell
# Raw Vocabulary
python -m src.vocab --out vocab.json

# Numeric Normalization Vocabulary
python -m src.vocab --use_norm --out vocab_norm.json
```

## Model Training

```powershell
# Baseline
python -m src.train --mode baseline

# Raw BiGRU
python -m src.train --mode bigru --vocab vocab.json --ckpt checkpoints/model_B.pt

# Numeric Normalization BiGRU
python -m src.train --mode bigru --vocab vocab_norm.json --use_norm --ckpt checkpoints/model_C.pt
```

## Evaluation & Prediction

```powershell
# Final Test Evaluation
python -m src.evaluate

# New Input Prediction
python -m src.predict --ckpt checkpoints/model_C.pt

# Detailed Result Analysis
python -m src.analyze_results
```

## Multi-seed Experiments

```powershell
# Seed 123
python -m src.train --mode bigru --config configs/config_seed123.json --vocab vocab.json --ckpt checkpoints/model_B_seed123.pt

python -m src.train --mode bigru --config configs/config_seed123.json --vocab vocab_norm.json --use_norm --ckpt checkpoints/model_C_seed123.pt

# Seed 2026
python -m src.train --mode bigru --config configs/config_seed2026.json --vocab vocab.json --ckpt checkpoints/model_B_seed2026.pt

python -m src.train --mode bigru --config configs/config_seed2026.json --vocab vocab_norm.json --use_norm --ckpt checkpoints/model_C_seed2026.pt
```

---

# 11. Repository Structure

```text
klue-ynat-dnlp-project/
│
├── configs/
│   ├── config.json
│   ├── config_seed123.json
│   └── config_seed2026.json
│
├── src/
│   ├── preprocess.py
│   ├── vocab.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── analyze_results.py
│   └── utils.py
│
├── outputs/
│   ├── data_summary.json
│   ├── vocab_stats_raw.json
│   ├── vocab_stats_norm.json
│   ├── experiment_comparison.csv
│   ├── confusion_matrix_*.csv
│   ├── per_class_metrics_*.csv
│   ├── error_analysis_candidates.csv
│   ├── new_inputs_5_predictions.json
│   ├── seed_stability_results.csv
│   ├── seed_stability_summary.csv
│   ├── classwise_BC_comparison.csv
│   ├── lengthwise_BC_comparison.csv
│   └── BC_prediction_transition.csv
│
├── vocab.json
├── vocab_norm.json
├── requirements.txt
├── README.md
├── changes.md
└── .gitignore
```

---

<div align="center">

**KLUE YNAT · Korean News Headline Classification**

Natural Language Processing Project

Built with Python & PyTorch

</div>
