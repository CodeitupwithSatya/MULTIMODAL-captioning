import argparse
from html import parser
import json
import os
import time
import random

import torch
from torch.utils.data import DataLoader
from transformers import (
    ViTImageProcessor,
    AutoTokenizer,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from dataset import VRSBenchDataset
from setup_data import ensure_data_ready

CHECKPOINT = "nlpconnect/vit-gpt2-image-captioning"


def build_model_and_tokenizer():
    feature_extractor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(CHECKPOINT)
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    return model, feature_extractor, tokenizer


def build_datasets(feature_extractor, tokenizer, subset_size=None):
    json_path, img_dir = ensure_data_ready()

    train_dataset = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="train")
    val_dataset = VRSBenchDataset(json_path, img_dir, feature_extractor, tokenizer, split="val")

    # Fixed: Use subset_size instead of out-of-scope args.subset
    if subset_size and subset_size > 0:
        # Set a seed so you get the exact same random subset if the notebook restarts
        random.seed(42) 
        random.shuffle(train_dataset.samples)
        
        train_dataset.samples = train_dataset.samples[:subset_size]
        val_dataset.samples = val_dataset.samples[: max(1, subset_size // 10)]

    return train_dataset, val_dataset


def log_run(log_path, run_name, elapsed_seconds, peak_memory_gb, train_result, args):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    entry = {
        "run_name": run_name,
        "fp16": args.fp16,
        "gradient_accumulation_steps": args.grad_accum,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "subset_size": args.subset,
        "elapsed_minutes": round(elapsed_seconds / 60, 2),
        "peak_gpu_memory_gb": round(peak_memory_gb, 3),
        "final_train_loss": train_result.training_loss,
    }

    # Append to a JSON-lines log so every run adds one row, nothing overwritten
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

    print("\n--- Run logged ---")
    print(json.dumps(entry, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--subset", type=int, default=None,
                         help="Use a small subset for smoke-testing before a full run")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/checkpoints")
    parser.add_argument("--log_path", type=str, default="/kaggle/working/repo/experiments_log.jsonl")
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--lr_scheduler_type", type=str, default="linear")
    args = parser.parse_args()

    print(f"Starting run: {args.run_name}")
    print(f"Config: epochs={args.epochs}, batch_size={args.batch_size}, "
          f"fp16={args.fp16}, grad_accum={args.grad_accum}, subset={args.subset}")

    model, feature_extractor, tokenizer = build_model_and_tokenizer()
    train_dataset, val_dataset = build_datasets(feature_extractor, tokenizer, subset_size=args.subset)

    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    run_output_dir = os.path.join(args.output_dir, args.run_name)

    training_args = Seq2SeqTrainingArguments(
    output_dir=run_output_dir,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    gradient_accumulation_steps=args.grad_accum,
    fp16=args.fp16,
    warmup_steps=args.warmup_steps,
    lr_scheduler_type=args.lr_scheduler_type,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=args.logging_steps,
    report_to="none",
    save_total_limit=1,
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start

    peak_memory_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    )

    print(f"\nTraining finished in {elapsed / 60:.2f} minutes")
    print(f"Peak GPU memory: {peak_memory_gb:.2f} GB")
    print(f"Final train loss: {train_result.training_loss:.4f}")

    log_run(args.log_path, args.run_name, elapsed, peak_memory_gb, train_result, args)

    # Save final model + tokenizer + feature extractor for later inference/eval
    final_dir = os.path.join(run_output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    feature_extractor.save_pretrained(final_dir)
    print(f"Model, tokenizer, and feature extractor saved to {final_dir}")
    

if __name__ == "__main__":
    main()