import argparse
from datasets import load_dataset, ClassLabel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from .model import DetectorConfig


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/detector_train.jsonl",
        help="JSONL with fields: text, label",
    )
    parser.add_argument(
        "--eval_path",
        type=str,
        default="data/detector_eval.jsonl",
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default="distilbert-base-uncased",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/detector",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    cfg = DetectorConfig(model_name_or_path=args.pretrained_model)

    # Load dataset
    dataset = load_dataset(
        "json",
        data_files={
            "train": args.train_path,
            "validation": args.eval_path,
        },
    )

    # Build label mapping from data if needed
    labels = sorted(
        list(
            set(
                example["label"]
                for example in dataset["train"]
            )
        )
    )
    # Optionally override cfg.label2id / id2label from labels order.

    class_label = ClassLabel(names=labels)

    def encode_labels(examples):
        examples["label_id"] = [class_label.str2int(l) for l in examples["label"]]
        return examples

    dataset = dataset.map(encode_labels)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)

    def preprocess(examples):
        enc = tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=256,
        )
        enc["labels"] = examples["label_id"]
        return enc

    tokenized = dataset.map(preprocess, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path,
        num_labels=len(class_label.names),
        id2label={i: n for i, n in enumerate(class_label.names)},
        label2id={n: i for i, n in enumerate(class_label.names)},
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        logging_dir=f"{args.output_dir}/logs",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()

