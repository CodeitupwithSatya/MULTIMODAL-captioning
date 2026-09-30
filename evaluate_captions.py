# evaluate_captions.py
import argparse
import json
import os
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import VisionEncoderDecoderModel, AutoImageProcessor, AutoTokenizer, AutoModel
import evaluate
from nltk import ngrams
from tqdm import tqdm

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready

# -----------------------------------------------------------------
# Step 1: Generate Captions
# -----------------------------------------------------------------
def generate_captions(model_dir, num_samples=None, batch_size=8, num_beams=4, max_length=180):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    
    # AutoImageProcessor adapts automatically to ViT or CLIP vision encoders
    feature_extractor = AutoImageProcessor.from_pretrained(model_dir)

    json_path, img_dir = ensure_data_ready()
    val_dataset = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="val")

    if num_samples:
        val_dataset.samples = val_dataset.samples[:num_samples]

    loader = DataLoader(val_dataset, batch_size=batch_size)

    predictions, references = [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Captions"):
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

def save_predictions_cache(cache_path, predictions, references, model_dir, num_beams, max_length):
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
# Step 2: Compute Metrics (Standard BLEU & BERT-BLEU4)
# -----------------------------------------------------------------
def compute_bleu_1_to_4(predictions, references):
    bleu_metric = evaluate.load("bleu")
    formatted_refs = [[r] for r in references]
    scores = {}
    for n in [1, 2, 3, 4]:
        result = bleu_metric.compute(
            predictions=predictions, references=formatted_refs, max_order=n
        )
        scores[f"BLEU-{n}"] = result["bleu"]
    return scores

def compute_bert_bleu_4(predictions, references):
    """
    Computes BERT-BLEU_4 measuring semantic similarity between candidate 
    and reference captions using contextual BERT embeddings.
    """
    print("\nLoading BERT model for BERT-BLEU4 computation...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").to(device)
    model.eval()

    def get_embeddings(ngram_list):
        if not ngram_list:
            return torch.empty(0, model.config.hidden_size).to(device)
        inputs = tokenizer(ngram_list, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        attention_mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask, 1)
        sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    total_bert_bleu = 0.0
    valid_samples = 0
    alpha = 0.5  # Length penalty coefficient[cite: 5]
    
    for pred, ref in tqdm(zip(predictions, references), total=len(predictions), desc="Computing BERT-BLEU4"):
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        
        Lc = len(pred_tokens)
        Lr = len(ref_tokens)
        
        if Lr == 0 or Lc == 0:
            continue
            
        # LP = exp(-alpha * |Lc - Lr| / Lr)[cite: 5]
        LP = math.exp(-alpha * abs(Lc - Lr) / Lr)
        
        log_Pn_sum = 0
        valid_n = True
        
        for n in range(1, 5):
            Cn = [' '.join(g) for g in ngrams(pred_tokens, n)]
            Rn = [' '.join(g) for g in ngrams(ref_tokens, n)]
            
            if not Rn or not Cn:
                valid_n = False
                break
                
            E_C = get_embeddings(Cn)
            E_R = get_embeddings(Rn)
            
            E_C = F.normalize(E_C, p=2, dim=1)
            E_R = F.normalize(E_R, p=2, dim=1)
            
            # Semantic Recall Matrix: max_{c in C_n} cos(E(c), E(r))[cite: 6]
            sim_matrix = torch.matmul(E_R, E_C.T)
            max_sims, _ = torch.max(sim_matrix, dim=1)
            
            Pn = torch.sum(max_sims).item() / len(Rn)
            
            if Pn <= 0:
                valid_n = False
                break
                
            log_Pn_sum += math.log(Pn)
            
        if valid_n:
            # Overall BERT-BLEU4 formula[cite: 5]
            bert_bleu4 = LP * math.exp(0.25 * log_Pn_sum)
            total_bert_bleu += bert_bleu4
            valid_samples += 1

    return total_bert_bleu / valid_samples if valid_samples > 0 else 0.0

METRIC_FUNCTIONS = {
    "bleu": compute_bleu_1_to_4,
    "bert_bleu4": compute_bert_bleu_4,
}

def compute_selected_metrics(predictions, references, selected):
    if selected is None:
        selected = list(METRIC_FUNCTIONS.keys())
    scores = {}
    for name in selected:
        print(f"\nComputing {name}...")
        result = METRIC_FUNCTIONS[name](predictions, references)
        if result is None:
            continue
        elif isinstance(result, dict):
            scores.update(result)
        else:
            scores["BERT-BLEU-4"] = result
    return scores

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

    metrics = compute_selected_metrics(preds, refs, args.metrics)

    print("\n--- Final Metrics ---")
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