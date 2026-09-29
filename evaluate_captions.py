# evaluate.py
# This script loads a trained captioning model, generates captions on the
# validation set, and computes ALL the standard captioning metrics used in
# the VRSBench paper itself: BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr.
# We also add BERTScore, a newer metric that compares MEANING using
# embeddings instead of exact word overlap - useful because BLEU/ROUGE can
# be harsh on captions that are worded differently but mean the same thing.

import argparse
import json

import torch
from torch.utils.data import DataLoader
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import evaluate

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready


# -----------------------------------------------------------------
# Step 1: generate captions with the trained model
# -----------------------------------------------------------------

def generate_captions(model_dir, num_samples=None, batch_size=8, num_beams=4):
    """
    Loads our fine-tuned model and runs it on the validation set to produce
    predicted captions. Returns two lists:
      predictions -> what the model generated
      references  -> the real ground-truth caption for each image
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
                max_length=128,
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
    # evaluate's bleu metric expects references as a LIST of possible
    # references per prediction, even if we only have one reference each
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
    Needs some NLTK data files, which we download automatically if missing.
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


def compute_cider(predictions, references):
    """
    CIDEr is the metric most specific to IMAGE captioning (it weighs words
    by how "informative" they are using TF-IDF, instead of treating every
    word equally like BLEU does). It comes from the pycocoevalcap package,
    the same one used to evaluate models on the COCO captioning benchmark.

    We do simple lowercase + whitespace tokenization ourselves before
    scoring, which avoids needing a Java-based tokenizer that pycocoevalcap
    normally uses (Kaggle may not have Java set up, so this keeps things
    simple and dependency-light).
    """
    try:
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        print("pycocoevalcap not installed - skipping CIDEr. Run: pip install pycocoevalcap")
        return None

    def simple_tokenize(text):
        return text.lower().strip()

    # pycocoevalcap expects dictionaries keyed by an id, where each value
    # is a LIST of caption strings
    gts = {i: [simple_tokenize(references[i])] for i in range(len(references))}
    res = {i: [simple_tokenize(predictions[i])] for i in range(len(predictions))}

    cider_scorer = Cider()
    score, _ = cider_scorer.compute_score(gts, res)
    return score


def compute_bertscore(predictions, references):
    """
    Unlike BLEU/ROUGE/CIDEr (which all compare exact or near-exact words),
    BERTScore compares MEANING using contextual embeddings. Two captions
    that say the same thing in different words can still score well here,
    even if they'd score poorly on BLEU.
    """
    try:
        from bert_score import score as bertscore_fn
    except ImportError:
        print("bert-score not installed - skipping BERTScore. Run: pip install bert-score")
        return None

    P, R, F1 = bertscore_fn(predictions, references, lang="en", verbose=False)
    return F1.mean().item()


def compute_all_metrics(predictions, references):
    print("\nComputing BLEU-1 to BLEU-4...")
    scores = compute_bleu_1_to_4(predictions, references)

    print("Computing METEOR...")
    scores["METEOR"] = compute_meteor(predictions, references)

    print("Computing ROUGE-L...")
    scores["ROUGE-L"] = compute_rouge_l(predictions, references)

    print("Computing CIDEr...")
    cider_score = compute_cider(predictions, references)
    if cider_score is not None:
        scores["CIDEr"] = cider_score

    print("Computing BERTScore...")
    bert_f1 = compute_bertscore(predictions, references)
    if bert_f1 is not None:
        scores["BERTScore-F1"] = bert_f1

    return scores


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=None,
                         help="Omit to evaluate on the full validation set")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--output_json", default=None,
                         help="Optional path to save metrics as JSON, e.g. results/vit_gpt2_5k.json")
    args = parser.parse_args()

    preds, refs = generate_captions(
        args.model_dir, args.num_samples, args.batch_size, args.num_beams
    )

    metrics = compute_all_metrics(preds, refs)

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
            "metrics": metrics,
        }
        with open(args.output_json, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nMetrics saved to: {args.output_json}")