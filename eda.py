# eda.py
# A REAL exploratory data analysis for VRSBench captioning - not just "look
# at one image". This computes dataset-wide statistics (caption length,
# vocabulary, image resolution, caption source/style patterns) and saves
# every chart as a PNG file, plus a markdown summary table, so everything
# here is directly reusable in a report or PPT without re-running anything.

import argparse
import json
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from setup_data import ensure_data_ready

OUTPUT_DIR = "/kaggle/working/repo/eda_outputs"


# -----------------------------------------------------------------
# Step 1: load and filter, same logic as dataset.py (kept consistent
# on purpose - EDA numbers should match what the model actually trains on)
# -----------------------------------------------------------------

def load_caption_samples(json_path):
    with open(json_path, "r") as f:
        all_annotations = json.load(f)

    caption_data = []
    for ann in all_annotations:
        human_prompt = ann["conversations"][0]["value"]
        if "[caption]" in human_prompt:
            caption_data.append({
                "image": ann["image"],
                "caption": ann["conversations"][1]["value"],
            })

    return all_annotations, caption_data


# -----------------------------------------------------------------
# Step 2: caption text statistics
# -----------------------------------------------------------------

def get_stopwords():
    """
    A small manual stopword list - avoids pulling in NLTK just for EDA.
    These are common words we don't want dominating a "most frequent
    words" chart (the, a, of, etc. would otherwise be every bar).
    """
    return set("""
        the a an of in on at to for and or with is are was were be been
        being this that these those it its as by from has have had
        which shows featuring showing visible located situated image
        can seen area
    """.split())


def compute_caption_stats(caption_data):
    word_counts = []
    char_counts = []
    all_words = []
    starting_words = []

    for item in caption_data:
        caption = item["caption"]
        words = caption.split()
        word_counts.append(len(words))
        char_counts.append(len(caption))
        all_words.extend(w.strip(".,").lower() for w in words)
        starting_words.append(" ".join(words[:3]).lower())

    stopwords = get_stopwords()
    filtered_words = [w for w in all_words if w not in stopwords and len(w) > 2]

    stats = {
        "total_captions": len(caption_data),
        "word_count": {
            "mean": float(np.mean(word_counts)),
            "median": float(np.median(word_counts)),
            "std": float(np.std(word_counts)),
            "min": int(np.min(word_counts)),
            "max": int(np.max(word_counts)),
        },
        "char_count": {
            "mean": float(np.mean(char_counts)),
            "median": float(np.median(char_counts)),
        },
        "vocabulary_size": len(set(all_words)),
        "total_word_instances": len(all_words),
        "top_20_words": Counter(filtered_words).most_common(20),
        "top_10_opening_phrases": Counter(starting_words).most_common(10),
    }
    return stats, word_counts, char_counts


def extract_source_distribution(caption_data):
    """
    VRSBench captions consistently mention where the image came from,
    e.g. "sourced from GoogleEarth", "provided by JL". We pull that out
    with a simple regex - useful to show as a pie/bar of data provenance.
    """
    pattern = re.compile(r"(?:from|by)\s+([A-Za-z]+)", re.IGNORECASE)
    sources = []
    for item in caption_data:
        match = pattern.search(item["caption"])
        if match:
            sources.append(match.group(1))
    return Counter(sources).most_common(10)


# -----------------------------------------------------------------
# Step 3: image resolution statistics (fast - PIL reads header only,
# doesn't decode full pixel data just to get .size)
# -----------------------------------------------------------------

def compute_image_stats(caption_data, img_dir, num_samples=2000, seed=42):
    import random
    sample_pool = caption_data if len(caption_data) <= num_samples else \
        random.Random(seed).sample(caption_data, num_samples)

    widths, heights = [], []
    missing = 0
    for item in sample_pool:
        img_path = os.path.join(img_dir, item["image"])
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(img_dir), item["image"])
        if not os.path.exists(img_path):
            missing += 1
            continue
        with Image.open(img_path) as im:
            w, h = im.size
            widths.append(w)
            heights.append(h)

    return {
        "sampled": len(widths),
        "missing": missing,
        "widths": widths,
        "heights": heights,
        "resolution_counts": Counter(zip(widths, heights)).most_common(5),
    }


# -----------------------------------------------------------------
# Step 4: plots - each saved as its own PNG for easy PPT embedding
# -----------------------------------------------------------------

def plot_caption_length_hist(word_counts, out_path):
    plt.figure(figsize=(7, 4.5))
    plt.hist(word_counts, bins=30, color="#378ADD", edgecolor="white")
    plt.axvline(np.mean(word_counts), color="#FF6B35", linestyle="--", linewidth=2,
                label=f"Mean = {np.mean(word_counts):.1f} words")
    plt.title("Caption Length Distribution (words)")
    plt.xlabel("Words per caption")
    plt.ylabel("Number of captions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_top_words_bar(top_words, out_path):
    words, counts = zip(*top_words)
    plt.figure(figsize=(8, 5))
    plt.barh(words[::-1], counts[::-1], color="#7F77DD")
    plt.title("Top 20 Most Frequent Content Words")
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_resolution_scatter(widths, heights, out_path):
    plt.figure(figsize=(6, 6))
    plt.scatter(widths, heights, alpha=0.3, s=12, color="#5F9A34")
    plt.title("Image Resolution Spread (sampled)")
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_source_distribution(sources, out_path):
    labels, counts = zip(*sources)
    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, counts, color="#D4537E")
    plt.title("Caption-Stated Image Source Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_sample_grid(caption_data, img_dir, out_path, n=6, seed=42):
    import random
    samples = random.Random(seed).sample(caption_data, n)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, item in zip(axes.flat, samples):
        img_path = os.path.join(img_dir, item["image"])
        if not os.path.exists(img_path):
            img_path = os.path.join(os.path.dirname(img_dir), item["image"])
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        caption_short = item["caption"][:90] + ("..." if len(item["caption"]) > 90 else "")
        ax.set_title(caption_short, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# -----------------------------------------------------------------
# Step 5: markdown summary, ready to paste into a report
# -----------------------------------------------------------------

def write_markdown_summary(stats, img_stats, sources, out_path):
    lines = [
        "# VRSBench Captioning — Dataset EDA Summary\n",
        f"- Total annotations (all tasks): includes captioning, VQA, referring\n",
        f"- Total captioning samples: **{stats['total_captions']}**\n",
        f"- Vocabulary size: **{stats['vocabulary_size']}** unique words "
        f"across {stats['total_word_instances']} word instances\n",
        "\n## Caption Length\n",
        f"| Metric | Words | Characters |\n|---|---|---|\n"
        f"| Mean | {stats['word_count']['mean']:.1f} | {stats['char_count']['mean']:.1f} |\n"
        f"| Median | {stats['word_count']['median']:.1f} | {stats['char_count']['median']:.1f} |\n"
        f"| Min / Max | {stats['word_count']['min']} / {stats['word_count']['max']} | — |\n",
        "\n## Image Resolution (sampled)\n",
        f"- Sampled {img_stats['sampled']} images ({img_stats['missing']} missing)\n",
        f"- Most common resolutions: {img_stats['resolution_counts']}\n",
        "\n## Top Caption-Stated Sources\n",
        f"{sources}\n",
        "\n## Top 10 Opening Phrases (style consistency check)\n",
        f"{stats['top_10_opening_phrases']}\n",
    ]
    with open(out_path, "w") as f:
        f.writelines(lines)


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------

def run_eda(image_sample_size=2000):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Step 1: Ensuring dataset files are present...")
    json_path, img_dir = ensure_data_ready()

    print("Step 2: Loading and filtering annotations...")
    all_annotations, caption_data = load_caption_samples(json_path)
    print(f"Total original samples (mixed tasks): {len(all_annotations)}")
    print(f"Total isolated captioning samples: {len(caption_data)}")

    print("\nStep 3: Computing caption text statistics...")
    stats, word_counts, char_counts = compute_caption_stats(caption_data)
    print(f"  Vocabulary size: {stats['vocabulary_size']}")
    print(f"  Mean caption length: {stats['word_count']['mean']:.1f} words "
          f"(min {stats['word_count']['min']}, max {stats['word_count']['max']})")
    print(f"  Top 5 words: {stats['top_20_words'][:5]}")

    print("\nStep 4: Extracting source distribution...")
    sources = extract_source_distribution(caption_data)
    print(f"  Top sources: {sources}")

    print(f"\nStep 5: Sampling {image_sample_size} images for resolution stats "
          f"(this reads image headers only, not full pixel data)...")
    img_stats = compute_image_stats(caption_data, img_dir, num_samples=image_sample_size)
    print(f"  Sampled {img_stats['sampled']} images, {img_stats['missing']} missing")
    print(f"  Most common resolutions: {img_stats['resolution_counts']}")

    print("\nStep 6: Saving charts...")
    plot_caption_length_hist(word_counts, f"{OUTPUT_DIR}/caption_length_hist.png")
    plot_top_words_bar(stats["top_20_words"], f"{OUTPUT_DIR}/top_words.png")
    plot_resolution_scatter(img_stats["widths"], img_stats["heights"], f"{OUTPUT_DIR}/resolution_scatter.png")
    plot_source_distribution(sources, f"{OUTPUT_DIR}/source_distribution.png")
    plot_sample_grid(caption_data, img_dir, f"{OUTPUT_DIR}/sample_grid.png")
    print(f"  Saved 5 charts to {OUTPUT_DIR}/")

    print("\nStep 7: Writing markdown summary...")
    write_markdown_summary(stats, img_stats, sources, f"{OUTPUT_DIR}/eda_summary.md")
    print(f"  Saved to {OUTPUT_DIR}/eda_summary.md")

    with open(f"{OUTPUT_DIR}/eda_stats.json", "w") as f:
        json.dump({"caption_stats": stats, "sources": sources}, f, indent=2, default=str)
    print(f"  Saved raw stats to {OUTPUT_DIR}/eda_stats.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_sample_size", type=int, default=2000)
    args = parser.parse_args()
    run_eda(args.image_sample_size)