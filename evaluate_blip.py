# evaluate_blip.py
# Evaluates a fine-tuned BLIP captioning model. This mirrors
# evaluate_captions.py almost exactly - same metrics, same caching setup -
# but BLIP has a different model class and generation API than our
# ViT-GPT2 VisionEncoderDecoderModel, so it needs its own generation step.
#
# We REUSE the metric-computation code from evaluate_captions.py instead of
# copy-pasting it, so if we ever fix a metric bug (like the CIDEr
# tokenization fix), it's fixed for BOTH scripts automatically.

import argparse
import json
import os
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from setup_data import ensure_data_ready
from dataset_common import load_caption_samples

# Reusing everything metric-related from our existing script
from evaluate_captions import (
    compute_selected_metrics,
    save_predictions_cache,
    load_predictions_cache,
    METRIC_FUNCTIONS,
)

# -----------------------------------------------------------------
# A minimal dataset just for evaluation 
# -----------------------------------------------------------------
class BLIPEvalDataset(Dataset):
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

        # Extract pixel_values using the BLIP processor
        pixel_values = self.processor(images=raw_image, return_tensors="pt")["pixel_values"].squeeze(0)

        return {"pixel_values": pixel_values, "caption": item["caption"]}


def collate_fn(batch):
    """
    Simple custom collate function to batch PyTorch tensors alongside plain strings.
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    captions = [item["caption"] for item in batch]
    return {"pixel_values": pixel_values, "captions": captions}


# -----------------------------------------------------------------
# Step 1: generate captions with the fine-tuned BLIP model
# -----------------------------------------------------------------
def generate_blip_captions(model_dir, num_samples=None, batch_size=8, num_beams=4, max_length=180):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Fallback in case processor configs are missing from the subfolder
    try:
        processor = BlipProcessor.from_pretrained(model_dir)
    except Exception:
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

    # Load model in FP16 for 2x faster inference on Kaggle T4
    model = BlipForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to(device)
    model.eval()

    json_path, img_dir = ensure_data_ready()
    _, val_samples = load_caption_samples(json_path)

    if num_samples:
        val_samples = val_samples[:num_samples]

    val_dataset = BLIPEvalDataset(val_samples, img_dir, processor)
    loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)

    predictions, references = [], []
    
    with torch.no_grad():
        # Added tqdm progress bar to prevent silent execution hangs
        for batch in tqdm(loader, desc="Generating BLIP Captions"):
            # Ensure pixel_values match the model's dtype (FP16)
            pixel_values = batch["pixel_values"].to(device, dtype=model.dtype)

            generated_ids = model.generate(
                pixel_values=pixel_values,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            preds = processor.batch_decode(generated_ids, skip_special_tokens=True)

            predictions.extend(preds)
            references.extend(batch["captions"])

    return predictions, references


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default=None,
                        help="Required unless --from_cache is used")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Omit to evaluate on the full validation set")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=180)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--cache_path", default=None,
                        help="e.g. cache/blip_10k_predictions.json")
    parser.add_argument("--from_cache", action="store_true")
    parser.add_argument("--metrics", nargs="+", default=None,
                        choices=list(METRIC_FUNCTIONS.keys()),
                        help="Which metric(s) to compute. Omit for all.")
    args = parser.parse_args()

    if args.from_cache:
        if not args.cache_path or not os.path.exists(args.cache_path):
            raise ValueError("--from_cache requires a valid --cache_path")
        print(f"Loading cached predictions from: {args.cache_path}")
        preds, refs = load_predictions_cache(args.cache_path)
    else:
        if not args.model_dir:
            raise ValueError("--model_dir is required unless --from_cache is used")
        preds, refs = generate_blip_captions(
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

    print("\n--- Final Metrics (BLIP) ---")
    print(f"Evaluated on {len(preds)} samples, num_beams={args.num_beams}")
    for name, value in metrics.items():
        print(f"{name:15s}: {value:.4f}")

    print("\n--- Sample Predictions ---")
    for i in range(min(5, len(preds))):
        print(f"\nPred: {preds[i]}")
        print(f"Ref:  {refs[i]}")

    if args.output_json:
        output = {
            "model_dir": args.model_dir,
            "num_samples": len(preds),
            "num_beams": args.num_beams,
            "max_length": args.max_length,
            "metrics": metrics,
        }
        with open(args.output_json, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nMetrics saved to: {args.output_json}")