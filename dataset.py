import os
import json
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import ViTImageProcessor, AutoTokenizer

from setup_data import ensure_data_ready


class VRSBenchDataset(Dataset):
    def __init__(
        self,
        json_path,
        img_dir,
        feature_extractor,
        tokenizer,
        max_length=128,
        split="train",
        val_ratio=0.05,
        seed=42,
    ):
        self.img_dir = img_dir
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(json_path, "r") as f:
            all_annotations = json.load(f)

        samples = []
        for ann in all_annotations:
            if "[caption]" in ann["conversations"][0]["value"]:
                samples.append({
                    "image": ann["image"],
                    "caption": ann["conversations"][1]["value"],
                })

        random.Random(seed).shuffle(samples)
        cutoff = int(len(samples) * (1 - val_ratio))
        self.samples = samples[:cutoff] if split == "train" else samples[cutoff:]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img_path = os.path.join(self.img_dir, sample["image"])
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(self.img_dir), sample["image"])

        image = Image.open(img_path).convert("RGB")

        pixel_values = self.feature_extractor(
            images=image, return_tensors="pt"
        )["pixel_values"].squeeze(0)

        encoding = self.tokenizer(
            sample["caption"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = encoding["input_ids"].squeeze(0).clone()
        attention_mask = encoding["attention_mask"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "decoder_attention_mask": attention_mask,
        }


if __name__ == "__main__":
    print("Initializing processor, tokenizer, and dataset...")

    CHECKPOINT = "nlpconnect/vit-gpt2-image-captioning"

    feature_extractor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    json_path, img_dir = ensure_data_ready()

    train_dataset = VRSBenchDataset(
        json_path, img_dir, feature_extractor, tokenizer, split="train"
    )
    val_dataset = VRSBenchDataset(
        json_path, img_dir, feature_extractor, tokenizer, split="val"
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    sample_batch = train_dataset[0]
    print("\n--- Tensor Shapes ---")
    print(f"pixel_values: {sample_batch['pixel_values'].shape}")
    print(f"labels: {sample_batch['labels'].shape}")
    print(f"decoder_attention_mask: {sample_batch['decoder_attention_mask'].shape}")

    loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print("\n--- Batch Shapes ---")
    print(f"pixel_values: {batch['pixel_values'].shape}")
    print(f"labels: {batch['labels'].shape}")