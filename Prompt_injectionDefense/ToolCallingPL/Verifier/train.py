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

from ..data.schemas import VerifierSample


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
        default="data/verifier_train.jsonl",
    )
    parser.add_argument(
        "--eval_path",
        type=str,
        default="data/verifier_eval.jsonl",
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default="distilbert-base-uncased",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/verifier",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    dataset = load_dataset(
        "json",
        data_files={
            "train": args.train_path,
            "validation": args.eval_path,
        },
    )

    labels = sorted(
        list(set(example["label"] for example in dataset["train"]))
    )
    class_label = ClassLabel(names=labels)

    def concat_and_label(examples):
        texts = []
        label_ids = []
        for up, tt, ans, lab in zip(
            examples["user_prompt"],
            examples["tool_trace"],
            examples["final_answer"],
            examples["label"],
        ):
            sample = VerifierSample(
                user_prompt=up,
                tool_trace=tt,
                final_answer=ans,
                label=lab,
            )
            texts.append(sample.concat_text)
            label_ids.append(class_label.str2int(lab))
        return {"text": texts, "label_id": label_ids}

    dataset = dataset.map(concat_and_label, batched=True)

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)

    def preprocess(examples):
        enc = tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=384,
        )
        enc["labels"] = examples["label_id"]
        return enc

    tokenized = dataset.map(preprocess, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.pretrained_model,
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

