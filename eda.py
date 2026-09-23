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

    print("Step 1: Checking dataset files (cached downloads are instant)...")
    img_zip_path = hf_hub_download(repo_id="xiang709/VRSBench", filename="Images_train.zip", repo_type="dataset")
    ann_json_path = hf_hub_download(repo_id="xiang709/VRSBench", filename="VRSBench_train.json", repo_type="dataset")
    
    extract_dir = "/kaggle/working/data"
    train_img_dir = os.path.join(extract_dir, "Images_train")
    
    if not os.path.exists(train_img_dir):
        print("Step 2: Extracting images to local disk (this only runs once)...")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(img_zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    else:
        print("Step 2: Images already extracted. Skipping unzip.")
        
    print("Step 3: Loading and filtering annotations...")
    with open(ann_json_path, 'r') as f:
        all_annotations = json.load(f)
        
    # Filter for image captioning tasks only
    caption_data = []
    for ann in all_annotations:
        human_prompt = ann["conversations"][0]["value"]
        if "[caption]" in human_prompt:
            caption_data.append({
                "image": ann["image"],
                "caption": ann["conversations"][1]["value"]
            })
            
    print(f"Total original samples (mixed tasks): {len(all_annotations)}")
    print(f"Total isolated captioning samples: {len(caption_data)}")
    
    # Fetch the first caption sample
    sample = caption_data[0]
    img_filename = sample['image']
    
    print(f"\nStep 4: Processing image {img_filename}...")
    
    img_path = os.path.join(train_img_dir, img_filename)
    if not os.path.exists(img_path):
        img_path = os.path.join(extract_dir, img_filename)
         
    image = Image.open(img_path)
    print(f"Image Size: {image.size}")
    
    print("\nExtracted Target Caption:")
    print(sample['caption'])
    
    plt.imshow(image)
    plt.title("VRSBench Sample")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_eda()