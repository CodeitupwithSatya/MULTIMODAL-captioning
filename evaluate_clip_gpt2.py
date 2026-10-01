"""
evaluate_clip_gpt2.py
Evaluation pipeline for custom ClipCap (CLIP + Projector + GPT-2)
"""

import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from transformers import (
    CLIPVisionModelWithProjection,
    CLIPImageProcessor,
    AutoTokenizer,
    GPT2LMHeadModel,
)
from tqdm import tqdm

from setup_data import ensure_data_ready
from dataset_common import load_caption_samples
from evaluate_captions import compute_selected_metrics, save_predictions_cache, load_predictions_cache, METRIC_FUNCTIONS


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

    def generate_caption(self, pixel_values, tokenizer, max_length=50, num_beams=4):
        batch_size = pixel_values.shape[0]
        clip_embeds = self.clip(pixel_values).image_embeds
        prefix_embeds = self.clip_project(clip_embeds).view(batch_size, self.prefix_len, -1)

        # Beam search requires matching attention mask dimensions for virtual prefix tokens
        attention_mask = torch.ones(
            (batch_size, self.prefix_len),
            dtype=torch.long,
            device=pixel_values.device,
        )

        generated_ids = self.gpt2.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            num_beams=num_beams,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


class ClipCapEvalDataset(Dataset):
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
        pixel_values = self.processor(images=raw_image, return_tensors="pt")["pixel_values"].squeeze(0)

        raw_caption = item["caption"]
        caption_str = raw_caption if isinstance(raw_caption, str) else raw_caption[0]

        return {"pixel_values": pixel_values, "caption": caption_str}


def collate_fn(batch):
    pixel_values = torch.stack([x["pixel_values"] for x in batch])
    captions = [x["caption"] for x in batch]
    return {"pixel_values": pixel_values, "captions": captions}


def generate_clipcap_captions(weights_path, num_samples=None, batch_size=8, num_beams=4, max_length=50):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(device)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

    model = ClipCapModel(clip_model, gpt2_model).to(device)

    if os.path.isdir(weights_path):
        target_file = os.path.join(weights_path, "clip_project.pt")
    else:
        target_file = weights_path

    if not os.path.exists(target_file):
        raise FileNotFoundError(
            f"Weight file not found at: {target_file}\n"
            "Ensure train_clipcap.py has completed successfully."
        )

    print(f"Loading weights from: {target_file}")
    model.clip_project.load_state_dict(torch.load(target_file, map_location=device))
    model.eval()

    json_path, img_dir = ensure_data_ready()
    _, val_samples = load_caption_samples(json_path)

    if num_samples:
        val_samples = val_samples[:num_samples]

    val_dataset = ClipCapEvalDataset(val_samples, img_dir, clip_proc)
    loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    predictions, references = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Captions"):
            pixels = batch["pixel_values"].to(device)
            preds = model.generate_caption(pixels, tokenizer, max_length=max_length, num_beams=num_beams)
            predictions.extend(preds)
            references.extend(batch["captions"])

    return predictions, references


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ClipCap Prefix Model")
    parser.add_argument("--model_dir", required=True, help="Directory containing clip_project.pt")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=50)
    parser.add_argument("--output_json", default="results_clipcap.json")
    parser.add_argument("--cache_path", default=None)
    parser.add_argument("--from_cache", action="store_true")
    parser.add_argument("--metrics", nargs="+", default=None, choices=list(METRIC_FUNCTIONS.keys()))
    args = parser.parse_args()

    if args.from_cache:
        preds, refs = load_predictions_cache(args.cache_path)
    else:
        preds, refs = generate_clipcap_captions(
            args.model_dir,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            max_length=args.max_length,
        )
        if args.cache_path:
            os.makedirs(os.path.dirname(args.cache_path) or ".", exist_ok=True)
            save_predictions_cache(args.cache_path, preds, refs, args.model_dir, args.num_beams, args.max_length)

    metrics = compute_selected_metrics(preds, refs, args.metrics)

    print("\n--- Final Metrics (CLIP+GPT-2 / ClipCap) ---")
    for name, value in metrics.items():
        print(f"{name:15s}: {value:.4f}")

    if args.output_json:
        output_payload = {
            "model_dir": args.model_dir,
            "num_samples": len(preds),
            "metrics": metrics,
        }
        with open(args.output_json, "w") as f:
            json.dump(output_payload, f, indent=2)
        print(f"\nSaved metrics to {args.output_json}")