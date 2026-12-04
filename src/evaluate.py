import argparse
import json
import os
import pickle

import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.models import BiGRUClassifier
from src.train import YNATDataset
from src.utils import load_config


def eval_bigru(ckpt_path, test_df, cfg):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(ckpt_path, map_location=device)

    with open(ckpt["vocab_path"], "r", encoding="utf-8") as f:
        vocab = json.load(f)

    ds = YNATDataset(
        test_df["title"].tolist(),
        test_df["label"].tolist(),
        vocab,
        cfg["max_len"],
        ckpt["use_norm"],
    )

    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=False
    )

    model = BiGRUClassifier(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=len(cfg["label_names"]),
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    preds = []

    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            preds.extend(
                logits.argmax(dim=-1).cpu().tolist()
            )

    acc = accuracy_score(test_df["label"], preds)
    macro_f1 = f1_score(
        test_df["label"],
        preds,
        average="macro"
    )

    return preds, acc, macro_f1


def main(config_path):
    cfg = load_config(config_path)

    test_df = pd.read_csv("data/test.csv")
    labels = cfg["label_names"]
    label_ids = list(range(len(labels)))

    os.makedirs("outputs", exist_ok=True)

    predictions_by_model = {}
    rows = []

    # A1: Majority Baseline
    with open(
        "checkpoints/baseline_majority.pkl", "rb"
    ) as f:
        majority_model = pickle.load(f)

    pred_maj = majority_model.predict(test_df["title"])

    predictions_by_model["A1_Majority"] = pred_maj

    rows.append({
        "Model": "A1: Majority Baseline",
        "Factor": "Majority class prediction",
        "Test Accuracy": round(
            accuracy_score(test_df["label"], pred_maj), 4
        ),
        "Test Macro-F1": round(
            f1_score(
                test_df["label"],
                pred_maj,
                average="macro"
            ), 4
        ),
    })

    # A2: TF-IDF + Logistic Regression
    with open(
        "checkpoints/baseline_tfidf.pkl", "rb"
    ) as f:
        vec, clf = pickle.load(f)

    pred_tfidf = clf.predict(
        vec.transform(test_df["title"])
    )

    predictions_by_model["A2_TFIDF"] = pred_tfidf

    rows.append({
        "Model": "A2: TF-IDF + LogReg",
        "Factor": "Word-level TF-IDF",
        "Test Accuracy": round(
            accuracy_score(test_df["label"], pred_tfidf), 4
        ),
        "Test Macro-F1": round(
            f1_score(
                test_df["label"],
                pred_tfidf,
                average="macro"
            ), 4
        ),
    })

    # B: Raw BiGRU
    pred_b, acc_b, f1_b = eval_bigru(
        "checkpoints/model_B.pt",
        test_df,
        cfg
    )

    predictions_by_model["B"] = pred_b

    rows.append({
        "Model": "B: BiGRU Raw",
        "Factor": "Original text",
        "Test Accuracy": round(acc_b, 4),
        "Test Macro-F1": round(f1_b, 4),
    })

    # C: Numeric Normalization BiGRU
    pred_c, acc_c, f1_c = eval_bigru(
        "checkpoints/model_C.pt",
        test_df,
        cfg
    )

    predictions_by_model["C"] = pred_c

    rows.append({
        "Model": "C: BiGRU Numeric Normalization",
        "Factor": "Numeric normalization only (<NUM>)",
        "Test Accuracy": round(acc_c, 4),
        "Test Macro-F1": round(f1_c, 4),
    })

    # Save comparison table
    comp_df = pd.DataFrame(rows)

    comp_df.to_csv(
        "outputs/experiment_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== FINAL TEST COMPARISON ===")
    print(comp_df.to_string(index=False))

    # Save confusion matrix and per-class metrics
    for model_key, predictions in predictions_by_model.items():

        cm = confusion_matrix(
            test_df["label"],
            predictions,
            labels=label_ids
        )

        cm_df = pd.DataFrame(
            cm,
            index=labels,
            columns=labels
        )

        cm_df.to_csv(
            f"outputs/confusion_matrix_{model_key}.csv",
            encoding="utf-8-sig"
        )

        report = classification_report(
            test_df["label"],
            predictions,
            labels=label_ids,
            target_names=labels,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).T

        report_df.to_csv(
            f"outputs/per_class_metrics_{model_key}.csv",
            encoding="utf-8-sig"
        )

    print("\nPer-class metrics and confusion matrices saved.")

    # Save C model error analysis candidates
    err_df = test_df.copy()

    err_df["true_label"] = [
        labels[int(i)] for i in err_df["label"]
    ]

    err_df["pred_label"] = [
        labels[int(i)] for i in pred_c
    ]

    errors = err_df[
        err_df["label"] != pred_c
    ].head(15).copy()

    errors["error_cause_note"] = ""

    errors[
        [
            "title",
            "true_label",
            "pred_label",
            "error_cause_note",
        ]
    ].to_csv(
        "outputs/error_analysis_candidates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nError candidates saved.")
    print("Total error candidates:", len(errors))

    # B? C? ?? ?? ?? ??
    sample_df = test_df[["title", "label"]].copy()

    sample_df["true_label"] = [
        labels[int(i)] for i in sample_df["label"]
    ]

    sample_df["original_token_count"] = (
        sample_df["title"].astype(str).str.split().str.len()
    )

    sample_df["B_pred_id"] = pred_b
    sample_df["C_pred_id"] = pred_c

    sample_df["B_pred_label"] = [
        labels[int(i)] for i in pred_b
    ]

    sample_df["C_pred_label"] = [
        labels[int(i)] for i in pred_c
    ]

    sample_df["B_correct"] = (
        sample_df["label"] == sample_df["B_pred_id"]
    )

    sample_df["C_correct"] = (
        sample_df["label"] == sample_df["C_pred_id"]
    )

    sample_df.to_csv(
        "outputs/test_predictions_B_C.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Individual B/C predictions saved.")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/config.json"
    )

    args = parser.parse_args()

    main(args.config)
