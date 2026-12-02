import argparse
import json
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from src.models import BiGRUClassifier
from src.preprocess import tokenize
from src.utils import load_config, set_seed
from src.vocab import encode


class YNATDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict, max_len: int, use_norm: bool):
        self.X = [encode(t, vocab, max_len, use_norm=use_norm) for t in texts]
        self.y = labels

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.y[idx], dtype=torch.long)


def train_baselines(cfg: dict):
    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Baseline A-1: 다수 클래스 분류기
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df["title"], train_df["label"])
    pred_dummy = dummy.predict(valid_df["title"])

    # Baseline A-2: TF-IDF + LogisticRegression (IDF는 train에서만 학습)
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, min_df=cfg["min_freq"])
    X_train = vec.fit_transform(train_df["title"])
    X_valid = vec.transform(valid_df["title"])
    clf = LogisticRegression(max_iter=1000, random_state=cfg["seed"])
    clf.fit(X_train, train_df["label"])
    pred_tfidf = clf.predict(X_valid)

    with open("checkpoints/baseline_majority.pkl", "wb") as f:
        pickle.dump(dummy, f)
    with open("checkpoints/baseline_tfidf.pkl", "wb") as f:
        pickle.dump((vec, clf), f)

    res = {
        "A_majority_valid": {
            "accuracy": round(accuracy_score(valid_df["label"], pred_dummy), 4),
            "macro_f1": round(f1_score(valid_df["label"], pred_dummy, average="macro"), 4),
        },
        "A_tfidf_valid": {
            "accuracy": round(accuracy_score(valid_df["label"], pred_tfidf), 4),
            "macro_f1": round(f1_score(valid_df["label"], pred_tfidf, average="macro"), 4),
        },
    }
    with open("outputs/baseline_valid_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Baseline valid 결과:", res)


def train_bigru(cfg: dict, vocab_path: str, use_norm: bool, ckpt_path: str):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    train_ds = YNATDataset(train_df["title"].tolist(), train_df["label"].tolist(), vocab, cfg["max_len"], use_norm)
    valid_ds = YNATDataset(valid_df["title"].tolist(), valid_df["label"].tolist(), vocab, cfg["max_len"], use_norm)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg["batch_size"], shuffle=False)

    model = BiGRUClassifier(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=len(cfg["label_names"]),
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    best_f1 = -1.0
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in valid_loader:
                logits = model(x.to(device))
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
                trues.extend(y.tolist())

        acc = accuracy_score(trues, preds)
        f1 = f1_score(trues, preds, average="macro")
        print(f"Epoch {epoch:02d} | valid acc={acc:.4f}, macro_f1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model_state": model.state_dict(), "use_norm": use_norm, "vocab_path": vocab_path}, ckpt_path)

    print(f"최고 valid macro_f1={best_f1:.4f} -> 저장 완료: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.json")
    parser.add_argument("--mode", choices=["baseline", "bigru"], required=True)
    parser.add_argument("--vocab", default="vocab.json")
    parser.add_argument("--use_norm", action="store_true")
    parser.add_argument("--ckpt", default="checkpoints/model_B.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if args.mode == "baseline":
        train_baselines(cfg)
    else:
        train_bigru(cfg, args.vocab, args.use_norm, args.ckpt)
