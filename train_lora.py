"""
train_lora.py
Experiment: Parameter-Efficient Fine-Tuning with LoRA on GPT-2 Decoder
"""

import argparse
import os
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    VisionEncoderDecoderModel,
    VisionEncoderDecoderConfig, 
    ViTImageProcessor,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

# --- PEFT CRASH FIX (Supports both get and set) ---
# Redirects PEFT's vocab_size check to the decoder so saving doesn't crash
VisionEncoderDecoderConfig.vocab_size = property(
    fget=lambda self: getattr(self.decoder, "vocab_size", None),
    fset=lambda self, val: setattr(self.decoder, "vocab_size", val),
)
# --------------------------------------------------

CHECKPOINT = "nlpconnect/vit-gpt2-image-captioning"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--run_name", default="vit_gpt2_5k_lora")
    args = parser.parse_args()

    from dataset import VRSBenchDataset
    from setup_data import ensure_data_ready

    json_path, img_dir = ensure_data_ready()
    feature_extractor = ViTImageProcessor.from_pretrained(CHECKPOINT)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = VisionEncoderDecoderModel.from_pretrained(CHECKPOINT)
    base_model.config.decoder_start_token_id = tokenizer.bos_token_id
    base_model.config.pad_token_id = tokenizer.pad_token_id
    
    # The redundant vocab_size explicit assignment was removed here to prevent AttributeError

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["c_attn"],
        lora_dropout=0.1,
        bias="none",
    )
    
    model = get_peft_model(base_model, lora_config)
    print("\n--- LoRA Trainable Parameters ---")
    model.print_trainable_parameters()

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
        learning_rate=2e-4, 
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    
    trainer.train()

    # Merge LoRA adapter into base weights so evaluate_captions.py can load it directly
    final_dir = f"{out_dir}/final"
    os.makedirs(final_dir, exist_ok=True)
    print("\nMerging LoRA adapter weights into base architecture...")
    merged_model = model.merge_and_unload()

    merged_model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    feature_extractor.save_pretrained(final_dir)
    print(f"Standalone merged model saved to: {final_dir}")


if __name__ == "__main__":
    main()