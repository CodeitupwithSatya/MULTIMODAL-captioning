import argparse
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from torch.utils.data import DataLoader
import evaluate

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready


def generate_captions(model_dir, num_samples=None, batch_size=8, num_beams=4):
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

            labels = batch["labels"].clone()
            labels[labels == -100] = tokenizer.pad_token_id
            refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

            predictions.extend(preds)
            references.extend([[r] for r in refs])

    return predictions, references


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=None,
                         help="Omit to evaluate on the full validation set")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=4)
    args = parser.parse_args()

    preds, refs = generate_captions(
        args.model_dir, args.num_samples, args.batch_size, args.num_beams
    )

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    bleu_score = bleu.compute(predictions=preds, references=refs)
    rouge_score = rouge.compute(
        predictions=preds, references=[r[0] for r in refs]
    )

    print("\n--- Final Metrics ---")
    print(f"Evaluated on {len(preds)} samples, num_beams={args.num_beams}")
    print(f"BLEU:    {bleu_score['bleu']:.4f}")
    print(f"ROUGE-L: {rouge_score['rougeL']:.4f}")

    print("\n--- Sample Predictions ---")
    for i in range(min(5, len(preds))):
        print(f"\nPred: {preds[i]}")
        print(f"Ref:  {refs[i][0]}")