from datasets import load_dataset
import matplotlib.pyplot as plt

def run_eda():
    # Stream the dataset directly from Hugging Face
    print("Loading VRSBench stream...")
    dataset = load_dataset("xiang709/VRSBench", name="VRSBench", split="train", streaming=True)
    
    # Fetch the first sample
    sample = next(iter(dataset))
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