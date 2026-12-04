from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import accuracy_score, f1_score
from src.utils import load_config

cfg = load_config("configs/config.json")
labels = cfg["label_names"]
label_ids = list(range(len(labels)))

output = Path("outputs")
output.mkdir(exist_ok=True)

# 1. 클래스별 성능 비교
b = pd.read_csv(
    output / "per_class_metrics_B.csv",
    index_col=0
)

c = pd.read_csv(
    output / "per_class_metrics_C.csv",
    index_col=0
)

class_rows = []

for label in labels:
    class_rows.append({
        "category": label,
        "B_precision": b.loc[label, "precision"],
        "C_precision": c.loc[label, "precision"],
        "precision_change_pp":
            (c.loc[label, "precision"] - b.loc[label, "precision"]) * 100,

        "B_recall": b.loc[label, "recall"],
        "C_recall": c.loc[label, "recall"],
        "recall_change_pp":
            (c.loc[label, "recall"] - b.loc[label, "recall"]) * 100,

        "B_f1": b.loc[label, "f1-score"],
        "C_f1": c.loc[label, "f1-score"],
        "f1_change_pp":
            (c.loc[label, "f1-score"] - b.loc[label, "f1-score"]) * 100,
    })

class_result = pd.DataFrame(class_rows)

class_result.to_csv(
    output / "classwise_BC_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== CLASS-WISE B/C COMPARISON =====")
print(class_result.round(4).to_string(index=False))


# 2. 제목 길이별 성능 분석
pred = pd.read_csv(
    output / "test_predictions_B_C.csv"
)

# 원문 제목 기준 공백 단위 토큰 수
bins = [0, 5, 8, 11, float("inf")]
bin_names = ["1-5", "6-8", "9-11", "12+"]

pred["length_group"] = pd.cut(
    pred["original_token_count"],
    bins=bins,
    labels=bin_names
)

length_rows = []

for group in bin_names:
    subset = pred[pred["length_group"] == group]

    if len(subset) == 0:
        continue

    y = subset["label"].astype(int)

    for model_name, pred_col in [
        ("B_Raw_BiGRU", "B_pred_id"),
        ("C_Numeric_BiGRU", "C_pred_id"),
    ]:
        y_pred = subset[pred_col].astype(int)

        length_rows.append({
            "title_length": group,
            "model": model_name,
            "sample_count": len(subset),
            "accuracy": accuracy_score(y, y_pred),
            "macro_f1": f1_score(
                y,
                y_pred,
                labels=label_ids,
                average="macro",
                zero_division=0
            )
        })

length_result = pd.DataFrame(length_rows)

length_result.to_csv(
    output / "lengthwise_BC_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== TITLE LENGTH ANALYSIS =====")
print(length_result.round(4).to_string(index=False))


# 3. B/C 정답 변화 분석
b_correct = pred["B_correct"].astype(bool)
c_correct = pred["C_correct"].astype(bool)

transition = pd.DataFrame([
    {
        "case": "B와 C 모두 정답",
        "count": int((b_correct & c_correct).sum())
    },
    {
        "case": "C만 정답",
        "count": int((~b_correct & c_correct).sum())
    },
    {
        "case": "B만 정답",
        "count": int((b_correct & ~c_correct).sum())
    },
    {
        "case": "B와 C 모두 오답",
        "count": int((~b_correct & ~c_correct).sum())
    }
])

transition.to_csv(
    output / "BC_prediction_transition.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== B/C PREDICTION TRANSITION =====")
print(transition.to_string(index=False))


# 4. C 모델의 주요 혼동 사례
cm = pd.read_csv(
    output / "confusion_matrix_C.csv",
    index_col=0
)

confusion_rows = []

for true_label in labels:
    for pred_label in labels:
        if true_label != pred_label:
            count = int(cm.loc[true_label, pred_label])

            if count > 0:
                confusion_rows.append({
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "error_count": count
                })

confusion_result = pd.DataFrame(confusion_rows)

confusion_result = confusion_result.sort_values(
    "error_count",
    ascending=False
).head(10)

confusion_result.to_csv(
    output / "top_confusion_pairs_C.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== TOP 10 CONFUSION PAIRS =====")
print(confusion_result.to_string(index=False))

print("\nAll additional analyses completed.")
