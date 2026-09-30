# evaluate_clip_gpt2.py
import argparse
import json
import os
import torch
from torch.utils.data import DataLoader
from transformers import VisionEncoderDecoderModel, CLIPImageProcessor, AutoTokenizer
from tqdm import tqdm

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready

from evaluate_captions import (
    compute_selected_metrics,
    save_predictions_cache,
    load_predictions_cache,
    METRIC_FUNCTIONS,
)

# -----------------------------------------------------------------
# Step 1: Generate captions with the fine-tuned CLIP+GPT2 model
# -----------------------------------------------------------------
def generate_clip_captions(model_dir, num_samples=None, batch_size=8, num_beams=4, max_length=180):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # Explicitly utilize CLIPImageProcessor for the CLIP vision encoder
    processor = CLIPImageProcessor.from_pretrained(model_dir)

    json_path, img_dir = ensure_data_ready()
    val_dataset = VRSBenchDataset(json_path, img_dir, processor, tokenizer, split="val")

    if num_samples:
        val_dataset.samples = val_dataset.samples[:num_samples]

    loader = DataLoader(val_dataset, batch_size=batch_size)

    predictions, references = [], []
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating CLIP+GPT2 Captions"):
            pixel_values = batch["pixel_values"].to(device)

            generated_ids = model.generate(
                pixel_values,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            labels = batch["labels"].clone()
            labels[labels == -100] = tokenizer.pad_token_id
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

            predictions.extend(preds)
            references.extend(refs)

    return predictions, references

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=180)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--cache_path", default=None)
    parser.add_argument("--from_cache", action="store_true")
    parser.add_argument("--metrics", nargs="+", default=None, choices=list(METRIC_FUNCTIONS.keys()))
    args = parser.parse_args()

    if args.from_cache:
        preds, refs = load_predictions_cache(args.cache_path)
    else:
        preds, refs = generate_clip_captions(
            args.model_dir, args.num_samples, args.batch_size,
            args.num_beams, args.max_length,
        )
        if args.cache_path:
            os.makedirs(os.path.dirname(args.cache_path) or ".", exist_ok=True)
            save_predictions_cache(
                args.cache_path, preds, refs,
                args.model_dir, args.num_beams, args.max_length,
            )

    metrics = compute_selected_metrics(preds, refs, args.metrics)

    print("\n--- Final Metrics (CLIP+GPT2) ---")
    for name, value in metrics.items():
        print(f"{name:15s}: {value:.4f}")

    if args.output_json:
        output = {
            "model_dir": args.model_dir,
            "num_samples": len(preds),
            "metrics": metrics,
        }
        with open(args.output_json, "w") as f:
            json.dump(output, f, indent=2)