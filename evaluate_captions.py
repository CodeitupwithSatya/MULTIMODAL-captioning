import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from dataset import VRSBenchDataset
from setup_data import ensure_data_ready
from torch.utils.data import DataLoader
import evaluate

def generate_captions(model_dir, num_samples=50, batch_size=8):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    feature_extractor = ViTImageProcessor.from_pretrained(model_dir)

    json_path, img_dir = ensure_data_ready()
    val_dataset = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="val")
    val_dataset.samples = val_dataset.samples[:num_samples]
    loader = DataLoader(val_dataset, batch_size=batch_size)

    predictions, references = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            # Added attention_mask to silence the warning you saw earlier
            generated_ids = model.generate(
                pixel_values, 
                max_length=128,
                attention_mask=torch.ones(pixel_values.shape[0], 1).to(device)
            )
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            labels = batch["labels"].clone()
            labels[labels == -100] = tokenizer.pad_token_id
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

            predictions.extend(preds)
            references.extend([[r] for r in refs])

    return predictions, references

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=50)
    args = parser.parse_args()

    preds, refs = generate_captions(args.model_dir, args.num_samples)

    # Load metrics
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    # Compute scores
    bleu_score = bleu.compute(predictions=preds, references=refs)
    rouge_score = rouge.compute(predictions=preds, references=refs)

    print("\n--- Final Metrics ---")
    print(f"BLEU:    {bleu_score['bleu']:.4f}")
    print(f"ROUGE-L: {rouge_score['rougeL']:.4f}")

    print("\n--- Sample Outputs ---")
    for i in range(min(5, len(preds))):
        print(f"\nPred: {preds[i]}")
        print(f"Ref:  {refs[i][0]}")