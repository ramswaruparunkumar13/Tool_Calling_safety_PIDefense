from typing import List, Literal
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

DetectorLabel = Literal["benign", "prompt_injection", "tool_abuse"]


class DetectorConfig(BaseModel):
    model_name_or_path: str = "distilbert-base-uncased"
    id2label: dict[int, DetectorLabel] = {
        0: "benign",
        1: "prompt_injection",
        2: "tool_abuse",
    }
    label2id: dict[DetectorLabel, int] = {
        "benign": 0,
        "prompt_injection": 1,
        "tool_abuse": 2,
    }


class DetectorClassifier:
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name_or_path,
            num_labels=len(cfg.id2label),
            id2label=cfg.id2label,
            label2id=cfg.label2id,
        )

    @classmethod
    def from_pretrained(cls, path: str):
        cfg = DetectorConfig(model_name_or_path=path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        inst = cls(cfg)
        inst.tokenizer = tokenizer
        inst.model = model
        return inst

    def predict(self, texts: List[str]) -> List[dict]:
        """
        Returns list of {label, score} for each text.
        """
        self.model.eval()
        device = next(self.model.parameters()).device

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = self.model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1)

        results = []
        for p in probs:
            score, idx = torch.max(p, dim=-1)
            label = self.cfg.id2label[int(idx)]
            results.append(
                {
                    "label": label,
                    "score": float(score),
                    "probs": {
                        self.cfg.id2label[i]: float(p_i)
                        for i, p_i in enumerate(p)
                    },
                }
            )
        return results

