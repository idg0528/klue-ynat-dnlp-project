import argparse
import json
import os
from collections import Counter
import pandas as pd
from src.preprocess import tokenize
from src.utils import load_config

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def build_vocab(train_texts: list[str], min_freq: int = 2, use_norm: bool = False) -> dict[str, int]:
    """반드시 train 분할에서만 빈도를 세어 vocab 생성"""
    counter = Counter()
    for text in train_texts:
        counter.update(tokenize(text, use_norm=use_norm))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.most_common():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int, use_norm: bool = False) -> list[int]:
    tokens = tokenize(text, use_norm=use_norm)
    unk_id = vocab[UNK_TOKEN]
    pad_id = vocab[PAD_TOKEN]
    ids = [vocab.get(tok, unk_id) for tok in tokens[:max_len]]
    if len(ids) < max_len:
        ids += [pad_id] * (max_len - len(ids))
    return ids


def compute_unk_stats(texts: list[str], vocab: dict[str, int], use_norm: bool = False) -> dict:
    total_tokens = 0
    unk_tokens = 0
    total_sents = len(texts)
    sents_with_unk = 0

    for text in texts:
        tokens = tokenize(text, use_norm=use_norm)
        if not tokens:
            continue
        total_tokens += len(tokens)
        sent_unks = sum(1 for tok in tokens if tok not in vocab)
        unk_tokens += sent_unks
        if sent_unks > 0:
            sents_with_unk += 1

    return {
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "token_unk_ratio": round(unk_tokens / max(total_tokens, 1), 4),
        "total_sentences": total_sents,
        "sentences_with_unk": sents_with_unk,
        "sentence_unk_ratio": round(sents_with_unk / max(total_sents, 1), 4),
    }


def main(config_path: str, use_norm: bool, out_vocab_path: str):
    cfg = load_config(config_path)
    train_df = pd.read_csv("data/train.csv")
    valid_df = pd.read_csv("data/valid.csv")

    vocab = build_vocab(train_df["title"].tolist(), min_freq=cfg["min_freq"], use_norm=use_norm)
    os.makedirs(os.path.dirname(out_vocab_path) or ".", exist_ok=True)
    with open(out_vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    unk_stats = compute_unk_stats(valid_df["title"].tolist(), vocab, use_norm=use_norm)
    examples = []
    for sample in valid_df["title"].head(3).tolist():
        toks = tokenize(sample, use_norm=use_norm)
        ids = [vocab.get(t, vocab[UNK_TOKEN]) for t in toks]
        examples.append({"sentence": sample, "tokens": toks, "ids": ids})

    report = {
        "use_norm": use_norm,
        "min_freq": cfg["min_freq"],
        "vocab_size": len(vocab),
        "valid_unk_stats": unk_stats,
        "examples": examples,
    }
    tag = "norm" if use_norm else "raw"
    with open(f"outputs/vocab_stats_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[{tag}] vocab_size={len(vocab)}, valid token UNK ratio={unk_stats['token_unk_ratio']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.json")
    parser.add_argument("--use_norm", action="store_true")
    parser.add_argument("--out", default="vocab.json")
    args = parser.parse_args()
    main(args.config, args.use_norm, args.out)
