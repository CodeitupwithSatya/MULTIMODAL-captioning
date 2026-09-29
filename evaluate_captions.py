# evaluate_captions.py
# This script loads a trained captioning model, generates captions on the
# validation set, and computes ALL the standard captioning metrics used in
# the VRSBench paper itself: BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr.
# We also add BERTScore, a newer metric that compares MEANING using
# embeddings instead of exact word overlap - useful because BLEU/ROUGE can
# be harsh on captions that are worded differently but mean the same thing.
#
# IMPORTANT: generation (running the model on every image) is the SLOW part.
# So every time we generate, we also SAVE the predictions/references to a
# JSON cache file. If you later want to recompute or fix just ONE metric
# (like we need to for CIDEr), you can load that cache instead of
# re-running the model from scratch.

import argparse
import json
import os
import re

import torch
from torch.utils.data import DataLoader
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import evaluate

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready


# -----------------------------------------------------------------
# Step 1: generate captions with the trained model
# -----------------------------------------------------------------

def generate_captions(model_dir, num_samples=None, batch_size=8, num_beams=4, max_length=180):
    """
    Loads our fine-tuned model and runs it on the validation set to produce
    predicted captions. Returns two lists:
      predictions -> what the model generated
      references  -> the real ground-truth caption for each image

    max_length was bumped from 128 to 180 - several of our earlier
    predictions looked like they were getting cut off mid-sentence, which
    can silently hurt BLEU/ROUGE since a truncated prediction rarely
    matches how the reference caption actually ends.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    feature_extractor = ViTImageProcessor.from_pretrained(model_dir)

    json_path, img_dir = ensure_data_ready()
    val_dataset = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="val")

    if num_samples:
        val_dataset.samples = val_dataset.samples[:num_samples]

    loader = DataLoader(val_dataset, batch_size=batch_size)

    predictions, references = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)

            generated_ids = model.generate(
                pixel_values,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            # labels have -100 in padded positions (so the loss ignores them) -
            # we need to put the real pad token back before decoding to text
            labels = batch["labels"].clone()
            labels[labels == -100] = tokenizer.pad_token_id
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

            predictions.extend(preds)
            references.extend(refs)  # one reference string per image

    return predictions, references


def save_predictions_cache(cache_path, predictions, references, model_dir, num_beams, max_length):
    """
    Saves generated predictions + references to a JSON file, so we never
    have to re-run the (slow) model just to recompute or fix a metric.
    """
    cache = {
        "model_dir": model_dir,
        "num_beams": num_beams,
        "max_length": max_length,
        "predictions": predictions,
        "references": references,
    }
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"\nPredictions cached to: {cache_path}")


def load_predictions_cache(cache_path):
    with open(cache_path, "r") as f:
        cache = json.load(f)
    return cache["predictions"], cache["references"]


# -----------------------------------------------------------------
# Step 2: compute every metric
# -----------------------------------------------------------------

def compute_bleu_1_to_4(predictions, references):
    """
    "BLEU-4" in papers usually means the CUMULATIVE BLEU score using up to
    4-grams (not just the 4-gram precision alone). To match how the
    VRSBench paper reports BLEU-1, BLEU-2, BLEU-3, BLEU-4 separately, we
    call the bleu metric four times, once per n-gram order.
    """
    bleu_metric = evaluate.load("bleu")
    formatted_refs = [[r] for r in references]

    scores = {}
    for n in [1, 2, 3, 4]:
        result = bleu_metric.compute(
            predictions=predictions, references=formatted_refs, max_order=n
        )
        scores[f"BLEU-{n}"] = result["bleu"]
    return scores


def compute_meteor(predictions, references):
    """
    METEOR rewards synonym/stem matches, not just exact word matches -
    generally considered more forgiving and human-aligned than BLEU.
    """
    import nltk
    for resource in ["wordnet", "omw-1.4", "punkt", "punkt_tab"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            print(f"Downloading NLTK resource: {resource} ...")
            nltk.download(resource, quiet=True)

    meteor_metric = evaluate.load("meteor")
    result = meteor_metric.compute(predictions=predictions, references=references)
    return result["meteor"]


def compute_rouge_l(predictions, references):
    rouge_metric = evaluate.load("rouge")
    result = rouge_metric.compute(predictions=predictions, references=references)
    return result["rougeL"]


def clean_for_cider(text):
    """
    FIX: our original tokenizer only lowercased the text, but didn't strip
    punctuation. CIDEr matches n-grams very strictly, so "image," and
    "image" were being counted as two completely different words - this
    was silently collapsing our CIDEr score toward zero even though the
    captions were actually reasonable. Stripping punctuation fixes this.
    """
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)  # remove all punctuation
    text = re.sub(r"\s+", " ", text).strip()  # collapse extra whitespace
    return text


def compute_cider(predictions, references):
    """
    CIDEr is the metric most specific to IMAGE captioning (it weighs words
    by how "informative" they are using TF-IDF, instead of treating every
    word equally like BLEU does). It comes from the pycocoevalcap package,
    the same one used to evaluate models on the COCO captioning benchmark.
    """
    try:
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        print("pycocoevalcap not installed - skipping CIDEr. Run: pip install pycocoevalcap")
        return None

    gts = {i: [clean_for_cider(references[i])] for i in range(len(references))}
    res = {i: [clean_for_cider(predictions[i])] for i in range(len(predictions))}

    cider_scorer = Cider()
    score, _ = cider_scorer.compute_score(gts, res)
    return score


def compute_bertscore(predictions, references):
    """
    Unlike BLEU/ROUGE/CIDEr (which all compare exact or near-exact words),
    BERTScore compares MEANING using contextual embeddings.
    """
    try:
        from bert_score import score as bertscore_fn
    except ImportError:
        print("bert-score not installed - skipping BERTScore. Run: pip install bert-score")
        return None

    P, R, F1 = bertscore_fn(predictions, references, lang="en", verbose=False)
    return F1.mean().item()


# Map metric names (as used on the command line) to their compute functions.
# This is what lets us run ONLY the metric(s) we ask for.
METRIC_FUNCTIONS = {
    "bleu": compute_bleu_1_to_4,       # returns a dict of 4 scores
    "meteor": compute_meteor,          # returns a single float
    "rouge": compute_rouge_l,          # returns a single float
    "cider": compute_cider,            # returns a single float
    "bertscore": compute_bertscore,    # returns a single float
}


def compute_selected_metrics(predictions, references, selected):
    """
    selected: a list of metric names to compute, e.g. ["cider"] or
    ["bleu", "meteor"]. If None, computes everything.
    """
    if selected is None:
        selected = list(METRIC_FUNCTIONS.keys())

    scores = {}
    for name in selected:
        print(f"Computing {name}...")
        result = METRIC_FUNCTIONS[name](predictions, references)

        if result is None:
            continue
        elif isinstance(result, dict):
            scores.update(result)  # bleu returns multiple sub-scores
        else:
            # give single-value metrics a nice display name
            display_name = {
                "meteor": "METEOR", "rouge": "ROUGE-L",
                "cider": "CIDEr", "bertscore": "BERTScore-F1",
            }.get(name, name)
            scores[display_name] = result

    return scores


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
    parser.add_argument("--output_json", default=None,
                         help="Path to save final metrics as JSON")
    parser.add_argument("--cache_path", default=None,
                         help="Path to save/load generated predictions, "
                              "e.g. cache/exp0_predictions.json")
    parser.add_argument("--from_cache", action="store_true",
                         help="Skip generation entirely - load predictions "
                              "from --cache_path instead (fast)")
    parser.add_argument("--metrics", nargs="+", default=None,
                         choices=list(METRIC_FUNCTIONS.keys()),
                         help="Which metric(s) to compute, e.g. --metrics cider. "
                              "Omit to compute all metrics.")
    args = parser.parse_args()

    # --- Get predictions, either by generating (slow) or loading (fast) ---
    if args.from_cache:
        if not args.cache_path or not os.path.exists(args.cache_path):
            raise ValueError("--from_cache requires a valid --cache_path pointing to an existing file")
        print(f"Loading cached predictions from: {args.cache_path}")
        preds, refs = load_predictions_cache(args.cache_path)
    else:
        if not args.model_dir:
            raise ValueError("--model_dir is required unless --from_cache is used")
        preds, refs = generate_captions(
            args.model_dir, args.num_samples, args.batch_size,
            args.num_beams, args.max_length,
        )
        if args.cache_path:
            os.makedirs(os.path.dirname(args.cache_path) or ".", exist_ok=True)
            save_predictions_cache(
                args.cache_path, preds, refs,
                args.model_dir, args.num_beams, args.max_length,
            )

    # --- Compute whichever metrics were asked for ---
    metrics = compute_selected_metrics(preds, refs, args.metrics)

    print("\n--- Final Metrics ---")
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