"""
train_blip.py
Experiment: Architecture Baseline — Salesforce BLIP Fine-Tuning
"""

import argparse
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    Trainer, TrainingArguments,
)
from setup_data import ensure_data_ready
from dataset_common import load_caption_samples

CHECKPOINT = "Salesforce/blip-image-captioning-base"


class BLIPVRSBenchDataset(Dataset):
    def __init__(self, samples, img_dir, processor):
        self.samples = samples
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path = os.path.join(self.img_dir, item["image"])
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(self.img_dir), item["image"])

        raw_image = Image.open(img_path).convert("RGB")

        encoding = self.processor(
            images=raw_image, text=item["caption"],
            padding="max_length", max_length=128, truncation=True,
            return_tensors="pt",
        )
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["labels"] = encoding["input_ids"].clone()
        encoding["labels"][encoding["labels"] == self.processor.tokenizer.pad_token_id] = -100
        return encoding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--run_name", default="blip_vrsbench_5k")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    json_path, img_dir = ensure_data_ready()

    train_samples, val_samples = load_caption_samples(json_path)
    if args.subset:
        train_samples = train_samples[:args.subset]
    val_samples = val_samples[:min(len(val_samples), 500)]

    processor = BlipProcessor.from_pretrained(CHECKPOINT)
    model = BlipForConditionalGeneration.from_pretrained(CHECKPOINT).to(device)

    train_ds = BLIPVRSBenchDataset(train_samples, img_dir, processor)
    val_ds = BLIPVRSBenchDataset(val_samples, img_dir, processor)

    out_dir = f"/kaggle/working/checkpoints/{args.run_name}"
    training_args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        num_train_epochs=args.epochs,
        fp16=args.fp16,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=5e-5,
        report_to="none",
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
    )
    trainer.train()

    final_dir = f"{out_dir}/final"
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)


if __name__ == "__main__":
    main()