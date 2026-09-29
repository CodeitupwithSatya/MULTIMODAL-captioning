"""
train_frozen_encoder.py
Experiment: Parameter-Freezing Ablation (Frozen ViT, Fine-Tuned GPT-2)
"""

import argparse
from transformers import (
    VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
)
from dataset import VRSBenchDataset
from setup_data import ensure_data_ready

CHECKPOINT = "nlpconnect/vit-gpt2-image-captioning"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--run_name", default="vit_gpt2_5k_frozen_encoder")
    args = parser.parse_args()

    json_path, img_dir = ensure_data_ready()
    feature_extractor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(CHECKPOINT)
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    for param in model.encoder.parameters():
        param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.2f}%)")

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
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        num_train_epochs=args.epochs,
        fp16=args.fp16,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=5e-5,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
    )
    trainer.train()

    final_dir = f"{out_dir}/final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    feature_extractor.save_pretrained(final_dir)


if __name__ == "__main__":
    main()