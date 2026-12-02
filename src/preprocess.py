import argparse
import json
import os
import re
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from src.utils import load_config


def normalize_text(text: str) -> str:
    """Model C 전용 단일 요인 정규화: 말머리 태그 제거 + 숫자 <NUM> 치환 + 문장부호 분리"""
    text = str(text).strip()
    # [속보], [단독], [포토] 등 대괄호 말머리 제거
    text = re.sub(r"\[[^\]]+\]", " ", text)
    # 숫자(정수/소수/퍼센트/연도 등)를 <NUM> 토큰으로 치환
    text = re.sub(r"\d+(?:[.,]\d+)?", " <NUM> ", text)
    # 주요 문장부호 앞뒤 공백 분리
    text = re.sub(r"([·…\"'“”‘’(),!?~/%])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, use_norm: bool = False) -> list[str]:
    if use_norm:
        text = normalize_text(text)
    else:
        text = str(text).strip()
    return [tok for tok in text.split() if tok]


def prepare_data(config_path: str = "configs/config.json"):
    cfg = load_config(config_path)
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    ds = load_dataset(cfg["dataset_name"], cfg["dataset_config"])
    raw_train = pd.DataFrame(ds["train"])[["title", "label"]]
    raw_test = pd.DataFrame(ds["validation"])[["title", "label"]]  # 공식 validation -> 최종 test 고정

    # 빈 문장 및 중복 제목 제거 (원문 기준)
    def clean_df(df: pd.DataFrame) -> pd.DataFrame:
        df = df.dropna(subset=["title", "label"]).copy()
        df["title"] = df["title"].astype(str).str.strip()
        df = df[df["title"] != ""]
        df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
        return df

    clean_train_full = clean_df(raw_train)
    clean_test = clean_df(raw_test)

    # train과 test 간 겹치는 동일 문장 제거 (누수 방지)
    train_titles = set(clean_train_full["title"])
    clean_test = clean_test[~clean_test["title"].isin(train_titles)].reset_index(drop=True)

    train_df, valid_df = train_test_split(
        clean_train_full,
        test_size=cfg["valid_ratio"],
        random_state=cfg["seed"],
        stratify=clean_train_full["label"],
    )

    train_df.to_csv("data/train.csv", index=False)
    valid_df.to_csv("data/valid.csv", index=False)
    clean_test.to_csv("data/test.csv", index=False)

    summary = {
        "source": f"{cfg['dataset_name']}/{cfg['dataset_config']} (Hugging Face)",
        "raw_train_count": len(raw_train),
        "raw_validation_as_test_count": len(raw_test),
        "train_count": len(train_df),
        "valid_count": len(valid_df),
        "test_count": len(clean_test),
        "train_label_dist": train_df["label"].value_counts().sort_index().to_dict(),
        "valid_label_dist": valid_df["label"].value_counts().sort_index().to_dict(),
        "test_label_dist": clean_test["label"].value_counts().sort_index().to_dict(),
    }
    with open("outputs/data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("데이터 준비 완료:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.json")
    args = parser.parse_args()
    prepare_data(args.config)
