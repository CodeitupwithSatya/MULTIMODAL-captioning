%%writefile /kaggle/working/repo/setup_data.py
from huggingface_hub import hf_hub_download, login
import zipfile
import shutil
import os


def ensure_data_ready(extract_dir="/kaggle/working/data"):
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    os.makedirs(extract_dir, exist_ok=True)

    train_img_dir = os.path.join(extract_dir, "Images_train")
    if not os.path.exists(train_img_dir):
        print("Downloading + extracting images...")
        img_zip_path = hf_hub_download(
            repo_id="xiang709/VRSBench", filename="Images_train.zip", repo_type="dataset"
        )
        with zipfile.ZipFile(img_zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)
    else:
        print("Images already present, skipping extraction.")

    json_dest = os.path.join(extract_dir, "VRSBench_train.json")
    if not os.path.exists(json_dest):
        print("Downloading annotations...")
        ann_json_path = hf_hub_download(
            repo_id="xiang709/VRSBench", filename="VRSBench_train.json", repo_type="dataset"
        )
        shutil.copy(ann_json_path, json_dest)
    else:
        print("Annotations already present, skipping download.")

    return json_dest, train_img_dir