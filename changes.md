# 구현 및 변경 내역 (changes.md)

## 1. 직접 구현한 부분
- `src/preprocess.py`: 중복/결측 제거, `train/valid/test` 누수 방지 분할, 모델 C용 뉴스 제목 정규화(`normalize_text`) 구현
- `src/vocab.py`: `train` 전용 빈도 집계, `<PAD>`/`<UNK>` 처리, `valid` 토큰/문장 단위 미등록어 비율 계산
- `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`: Baseline A, BiGRU B/C 학습·저장·불러오기·오류 후보 추출 구현

## 2. 참고한 외부 코드 및 AI 사용 내역
- 데이터 로드: Hugging Face `datasets` (`klue/ynat`)
- AI 사용 내역: 프로젝트 파이프라인 뼈대 설계 참고 후 직접 실행 및 실험·오류 분석 수행

## 3. 팀원별 역할
- [이름]: 데이터 전처리·어휘 구축·실험·보고서 작성
