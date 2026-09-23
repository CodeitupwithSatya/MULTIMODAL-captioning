from datasets import load_dataset
from huggingface_hub import login
import matplotlib.pyplot as plt
import os

def run_eda():
    # Log in using the token from the environment
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Successfully logged into Hugging Face.")

    print("Step 1: Connecting to Hugging Face...")
    # Note: Removed name="VRSBench" to fix the BuilderConfig error
    dataset = load_dataset("xiang709/VRSBench", split="train", streaming=True)
    
    print("Step 2: Fetching the first image from the stream (Downloading...)")
    sample = next(iter(dataset))
    
    print("Step 3: Processing image...")
    image = sample['image']
    print(f"Image Size: {image.size}")
    
    print("\nCaption:")
    print(sample['caption'])
    
    plt.imshow(image)
    plt.title("VRSBench Sample")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_eda()