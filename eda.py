import matplotlib.pyplot as plt
from PIL import Image
import json
import os

from setup_data import ensure_data_ready


def run_eda():
    print("Step 1: Ensuring dataset files are present...")
    json_path, img_dir = ensure_data_ready()

    print("Step 2: Loading and filtering annotations...")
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

    print(f"Total original samples (mixed tasks): {len(all_annotations)}")
    print(f"Total isolated captioning samples: {len(caption_data)}")

    # Fetch the first caption sample
    sample = caption_data[0]
    img_filename = sample["image"]

    print(f"\nStep 3: Processing image {img_filename}...")

    img_path = os.path.join(img_dir, img_filename)
    if not os.path.exists(img_path):
        img_path = os.path.join(os.path.dirname(img_dir), img_filename)

    image = Image.open(img_path)
    print(f"Image Size: {image.size}")

    print("\nExtracted Target Caption:")
    print(sample["caption"])

    plt.imshow(image)
    plt.title("VRSBench Sample")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    run_eda()