# 구현 및 변경 내역 (changes.md)

## 1. 직접 구현 및 수정한 부분

- `src/preprocess.py`: KLUE YNAT 로드, 결측/중복 처리, 공식 Train의 9:1 Train/Validation 분할, 공식 Validation을 최종 Test로 지정. C 모델의 숫자 정규화(`\d+(?:[.,]\d+)?` → `<NUM>`) 구현.
- `src/vocab.py`: Train 전용 토큰 빈도 집계, 최소 빈도 2, PAD/UNK ID 관리, Validation 토큰 및 문장 단위 UNK 통계 저장, 문장-토큰-ID 예시 생성.
- `src/models.py`: Embedding + 양방향 GRU + PAD-mask mean pooling + Linear 분류기 구현. `pack_padded_sequence`로 PAD가 GRU 문맥 처리에 포함되지 않도록 수정.
- `src/train.py`: Majority 및 TF-IDF 기준선, Raw BiGRU 및 숫자 정규화 BiGRU의 학습/검증/최적 체크포인트 저장.
- `src/evaluate.py`: A1/A2/B/C Test 비교, 모델별 혼동행렬 및 클래스별 Precision/Recall/F1 저장, C 모델 오답 후보 추출.
- `src/predict.py`: 학습된 C 체크포인트를 불러와 새로운 뉴스 제목 5개 예측 및 Softmax confidence 저장.

## 2. 참고한 외부 코드 및 AI 사용 내역

- 데이터 로드: Hugging Face `datasets` 라이브러리 및 KLUE YNAT 데이터셋.
- 주요 라이브러리: PyTorch, scikit-learn, pandas, NumPy.
- AI 활용: 실험 설계 검토, 코드 수정 방향 제안, Padding 처리 및 평가 산출 코드 디버깅, 결과 해석과 문서 초안 작성에 AI 도구를 보조적으로 사용했다. 실제 학습·평가 명령 실행과 콘솔 결과 확인은 프로젝트 작업 환경에서 수행했다. 제출 전 AI 제안 코드와 설명을 팀이 검토해야 한다.

## 3. 팀원별 역할

- 임도균 : 데이터 전처리, 어휘 구축, 모델 구현 및 실험 실행, 결과 분석, 보고서 작성.


## 추가 실험 및 분석 업데이트

### 추가 구현
- Seed 42, 123, 2026을 이용한 Raw BiGRU 및 Numeric BiGRU 반복 학습을 수행하였다.
- `src/evaluate.py`에 B/C 개별 Test 예측 결과 저장 기능을 추가하였다.
- `src/analyze_results.py`를 작성하여 분야별 성능, 제목 길이별 성능, 예측 전환 및 주요 혼동 유형을 분석하였다.
- Seed별 실험 로그와 평균·표준편차 결과를 CSV로 저장하였다.
- 데이터 분할 간 제목 중복 후보를 원본 GUID, URL, 발행 시각과 비교하여 기록하였다.

### 실험 해석
- Seed 반복 실험은 동일한 데이터 분할에서 초기화 Seed만 변경한 Validation 안정성 확인이다.
- Seed 123과 2026의 결과는 Test 모델 선택에 사용하지 않았다.
- 최종 Test 점수는 기존 Seed 42 모델의 결과로 유지하였다.
- 제목 길이 12개 이상 구간은 표본이 3개이므로 일반화된 해석에서 제외하였다.

### AI 도구 활용 내역
- AI 도구는 코드 수정 방향 제안, 실행 오류 해결, 실험 결과 해석 및 문서 초안 작성에 보조적으로 활용하였다.
- 실제 코드 실행, 학습, 평가, 결과 확인 및 최종 내용 검토는 프로젝트 환경에서 수행하였다.
