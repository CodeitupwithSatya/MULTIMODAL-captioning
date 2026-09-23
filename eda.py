from huggingface_hub import hf_hub_download, login
import matplotlib.pyplot as plt
from PIL import Image
import zipfile
import json
import os

def run_eda():
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    print("Step 1: Downloading dataset files (this takes a minute on Kaggle's fast network)...")
    img_zip_path = hf_hub_download(repo_id="xiang709/VRSBench", filename="Images_train.zip", repo_type="dataset")
    ann_json_path = hf_hub_download(repo_id="xiang709/VRSBench", filename="VRSBench_train.json", repo_type="dataset")
    
    print("Step 2: Extracting images to local disk...")
    extract_dir = "/kaggle/working/data"
    os.makedirs(extract_dir, exist_ok=True)
    
    with zipfile.ZipFile(img_zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
        
    print("Step 3: Loading annotations...")
    with open(ann_json_path, 'r') as f:
        annotations = json.load(f)
        
    print(f"Total training samples: {len(annotations)}")
    
    # Fetch the first sample
    sample = annotations[0]
    img_filename = sample['image']
    
    print(f"\nStep 4: Processing image {img_filename}...")
    
    # Handle the extracted folder structure
    img_path = os.path.join(extract_dir, "Images_train", img_filename)
    if not os.path.exists(img_path):
        img_path = os.path.join(extract_dir, img_filename)
         
    image = Image.open(img_path)
    print(f"Image Size: {image.size}")
    
    print("\nCaption:")
    print(sample['caption'])
    
    plt.imshow(image)
    plt.title("VRSBench Sample")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_eda()