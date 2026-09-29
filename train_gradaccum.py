"""
train_gradaccum.py
Experiment: Gradient Accumulation + DataLoader Optimization (ViT + GPT-2)
"""

import argparse
import torch
from transformers import (
    VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
)
from dataset import VRSBenchDataset
from setup_data import ensure_data_ready

CHECKPOINT = "nlpconnect/vit-gpt2-image-captioning"  # matches your baseline runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", action="store_true")   # default False now
    parser.add_argument("--fp16", action="store_true")         # default False now
    parser.add_argument("--run_name", default="vit_gpt2_5k_gradaccum2")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    json_path, img_dir = ensure_data_ready()

    feature_extractor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(CHECKPOINT).to(device)
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    train_ds = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="train")
    val_ds = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="val")

    if args.subset:
        train_ds.samples = train_ds.samples[:args.subset]
        val_ds.samples = val_ds.samples[:min(len(val_ds.samples), 500)]

    out_dir = f"/kaggle/working/checkpoints/{args.run_name}"
    training_args = Seq2SeqTrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=args.pin_memory,
        num_train_epochs=args.epochs,
        fp16=args.fp16,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=5e-5,
        weight_decay=0.01,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
    )

    metrics = trainer.train()

    final_dir = f"{out_dir}/final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    feature_extractor.save_pretrained(final_dir)
    print("\nTraining Metrics:", metrics)


if __name__ == "__main__":
    main()