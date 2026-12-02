import argparse
import json
import torch
import torch.nn.functional as F
from src.models import BiGRUClassifier
from src.utils import load_config
from src.vocab import encode

DEMO_INPUTS = [
    "[속보] 삼성전자 3분기 영업이익 10조 돌파…반도체 회복세",
    "손흥민 리그 10호골 폭발…토트넘 극적 역전승",
    "여야 예산안 협상 난항…본회의 처리 또 연기",
    "서울 아파트 전셋값 15주 연속 상승세 지속",
    "AI 챗봇 저작권 분쟁 확산…미국 법원 첫 판결 주목",
]


def predict_texts(texts: list[str], ckpt_path: str, config_path: str = "configs/config.json"):
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    with open(ckpt["vocab_path"], "r", encoding="utf-8") as f:
        vocab = json.load(f)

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

    x = torch.tensor(
        [encode(t, vocab, cfg["max_len"], use_norm=ckpt["use_norm"]) for t in texts],
        dtype=torch.long,
    ).to(device)

    with torch.no_grad():
        probs = F.softmax(model(x), dim=-1).cpu()

    results = []
    for text, p in zip(texts, probs):
        idx = int(p.argmax())
        results.append({
            "input": text,
            "pred_label": cfg["label_names"][idx],
            "confidence": round(float(p[idx]), 4),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/model_C.pt")
    parser.add_argument("--config", default="configs/config.json")
    args = parser.parse_args()

    res = predict_texts(DEMO_INPUTS, args.ckpt, args.config)
    with open("outputs/new_inputs_5_predictions.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
