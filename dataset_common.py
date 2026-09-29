# dataset_common.py
# Shared helper so every training script filters/splits VRSBench captions
# the SAME way as our original dataset.py — avoids the schema bugs we just
# hit in train_blip.py and train_clipcap.py.

import json
import random


def load_caption_samples(json_path, val_ratio=0.05, seed=42):
    with open(json_path, "r") as f:
        all_annotations = json.load(f)

    samples = []
    for ann in all_annotations:
        if "[caption]" in ann["conversations"][0]["value"]:
            samples.append({
                "image": ann["image"],
                "caption": ann["conversations"][1]["value"],
            })

    random.Random(seed).shuffle(samples)
    cutoff = int(len(samples) * (1 - val_ratio))
    return samples[:cutoff], samples[cutoff:]  # train, val