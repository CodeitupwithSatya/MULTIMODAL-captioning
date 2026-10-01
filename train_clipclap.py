"""
train_clipcap.py
Architecture: CLIP (ViT-B/32) + MLP Projection (ClipCap) + Frozen GPT-2
"""

import argparse
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import (
    CLIPVisionModelWithProjection,
    CLIPImageProcessor,
    AutoTokenizer,
    GPT2LMHeadModel,
)
from setup_data import ensure_data_ready
from dataset_common import load_caption_samples


class ClipCapModel(nn.Module):
    def __init__(self, clip_model, gpt2_model, prefix_len=10):
        super().__init__()
        self.clip = clip_model
        self.gpt2 = gpt2_model
        self.prefix_len = prefix_len

        clip_dim = clip_model.config.projection_dim
        gpt_dim = gpt2_model.config.n_embd
        self.clip_project = nn.Sequential(
            nn.Linear(clip_dim, gpt_dim * prefix_len),
            nn.Tanh(),
        )

    def forward(self, pixel_values, input_ids, attention_mask=None, labels=None):
        clip_embeds = self.clip(pixel_values).image_embeds
        prefix_embeds = self.clip_project(clip_embeds).view(
            pixel_values.shape[0], self.prefix_len, -1
        )

        token_embeds = self.gpt2.transformer.wte(input_ids)
        inputs_embeds = torch.cat((prefix_embeds, token_embeds), dim=1)

        if attention_mask is not None:
            prefix_mask = torch.ones(
                (attention_mask.shape[0], self.prefix_len),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat((prefix_mask, attention_mask), dim=1)

        if labels is not None:
            prefix_labels = torch.full(
                (labels.shape[0], self.prefix_len),
                -100,
                dtype=torch.long,
                device=labels.device,
            )
            labels = torch.cat((prefix_labels, labels), dim=1)

        return self.gpt2(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )


class ClipCapDataset(Dataset):
    def __init__(self, samples, img_dir, processor, tokenizer):
        self.samples = samples
        self.img_dir = img_dir
        self.processor = processor
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path = os.path.join(self.img_dir, item["image"])
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(self.img_dir), item["image"])

        raw_image = Image.open(img_path).convert("RGB")
        pixel_values = self.processor(images=raw_image, return_tensors="pt")["pixel_values"].squeeze(0)

        raw_caption = item["caption"]
        caption_str = raw_caption if isinstance(raw_caption, str) else raw_caption[0]

        tokenized = self.tokenizer(
            caption_str,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def main():
    parser = argparse.ArgumentParser(description="Train ClipCap Prefix Projector")
    parser.add_argument("--subset", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--run_name", default="clipcap_vrsbench_5k")
    parser.add_argument("--fp16", action="store_true", help="Enable mixed-precision training")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    json_path, img_dir = ensure_data_ready()

    train_samples, _ = load_caption_samples(json_path)
    if args.subset:
        train_samples = train_samples[:args.subset]

    clip_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(device)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

    # Freeze encoders and decoder; optimize only prefix projection MLP
    for p in clip_model.parameters():
        p.requires_grad = False
    for p in gpt2_model.parameters():
        p.requires_grad = False

    model = ClipCapModel(clip_model, gpt2_model).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters (Mapping Network Only): {trainable_params / 1e6:.2f}M")

    train_ds = ClipCapDataset(train_samples, img_dir, clip_proc, tokenizer)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    optimizer = torch.optim.AdamW(model.clip_project.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)

    model.train()
    loss_log = []
    for epoch in range(args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader):
            optimizer.zero_grad()
            pixels = batch["pixel_values"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=args.fp16):
                out = model(pixels, ids, attention_mask=mask, labels=labels)
                loss = out.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            if (step + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Step [{step+1}/{len(loader)}] Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        loss_log.append(avg_loss)
        print(f"Epoch {epoch+1} Complete - Average Loss: {avg_loss:.4f}")

    out_dir = f"/kaggle/working/checkpoints/{args.run_name}"
    os.makedirs(out_dir, exist_ok=True)
    target_weights = os.path.join(out_dir, "clip_project.pt")
    torch.save(model.clip_project.state_dict(), target_weights)

    with open(os.path.join(out_dir, "loss_log.json"), "w") as f:
        json.dump(loss_log, f, indent=2)

    print(f"Artifacts successfully written to: {out_dir}")


if __name__ == "__main__":
    main()