import argparse
import json
import os
import pickle
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.models import BiGRUClassifier
from src.preprocess import tokenize
from src.train import YNATDataset
from src.utils import load_config


def eval_bigru(ckpt_path: str, test_df: pd.DataFrame, cfg: dict) -> tuple[list[int], float, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    with open(ckpt["vocab_path"], "r", encoding="utf-8") as f:
        vocab = json.load(f)

    ds = YNATDataset(test_df["title"].tolist(), test_df["label"].tolist(), vocab, cfg["max_len"], ckpt["use_norm"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False)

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
            preds.extend(model(x.to(device)).argmax(dim=-1).cpu().tolist())

    acc = accuracy_score(test_df["label"], preds)
    f1 = f1_score(test_df["label"], preds, average="macro")
    return preds, acc, f1


def main(config_path: str):
    cfg = load_config(config_path)
    test_df = pd.read_csv("data/test.csv")
    labels = cfg["label_names"]
    os.makedirs("outputs", exist_ok=True)

    rows = []

    with open("checkpoints/baseline_majority.pkl", "rb") as f:
        dummy = pickle.load(f)
    pred_maj = dummy.predict(test_df["title"])
    rows.append({
        "Model": "A1: Majority Baseline",
        "Factor": "최빈 클래스 예측",
        "Test Accuracy": round(accuracy_score(test_df["label"], pred_maj), 4),
        "Test Macro-F1": round(f1_score(test_df["label"], pred_maj, average="macro"), 4),
    })

    with open("checkpoints/baseline_tfidf.pkl", "rb") as f:
        vec, clf = pickle.load(f)
    pred_tfidf = clf.predict(vec.transform(test_df["title"]))
    rows.append({
        "Model": "A2: TF-IDF + LogReg",
        "Factor": "통계적 기준선 (어절 TF-IDF)",
        "Test Accuracy": round(accuracy_score(test_df["label"], pred_tfidf), 4),
        "Test Macro-F1": round(f1_score(test_df["label"], pred_tfidf, average="macro"), 4),
    })

    pred_b, acc_b, f1_b = eval_bigru("checkpoints/model_B.pt", test_df, cfg)
    rows.append({
        "Model": "B: BiGRU (Raw)",
        "Factor": "원문 공백 어절 토큰화",
        "Test Accuracy": round(acc_b, 4),
        "Test Macro-F1": round(f1_b, 4),
    })

    pred_c, acc_c, f1_c = eval_bigru("checkpoints/model_C.pt", test_df, cfg)
    rows.append({
        "Model": "C: BiGRU (Normalized)",
        "Factor": "말머리·숫자<NUM>·문장부호 정규화 추가",
        "Test Accuracy": round(acc_c, 4),
        "Test Macro-F1": round(f1_c, 4),
    })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv("outputs/experiment_comparison.csv", index=False)
    print("\n=== Test 실험 비교표 ===")
    print(comp_df.to_string(index=False))

    # 모델 C 기준 Confusion Matrix 저장
    cm = pd.DataFrame(confusion_matrix(test_df["label"], pred_c), index=labels, columns=labels)
    cm.to_csv("outputs/confusion_matrix_C.csv")

    # 오류 분석용 오답 샘플 추출 (10개 이상 확보 후 직접 원인 기입)
    err_df = test_df.copy()
    err_df["true_label"] = [labels[i] for i in err_df["label"]]
    err_df["pred_label"] = [labels[i] for i in pred_c]
    errors = err_df[err_df["label"] != pred_c].head(15).copy()
    errors["error_cause_note"] = ""
    errors[["title", "true_label", "pred_label", "error_cause_note"]].to_csv(
        "outputs/error_analysis_candidates.csv", index=False
    )
    print("\n오류 분석 후보 저장 완료: outputs/error_analysis_candidates.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.json")
    args = parser.parse_args()
    main(args.config)
