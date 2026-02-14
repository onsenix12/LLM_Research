from datasets import load_dataset
from tqdm import tqdm

# Load the dataset in streaming mode
ds = load_dataset("DaniilOr/CoDET-M4", split="train", streaming=True)

print("Scanning ENTIRE dataset for unique model names...")
unique_models = set()

# We scan until the stream ends
for i, sample in tqdm(enumerate(ds)):
    # Add the model name to our set
    unique_models.add(sample['model'])
    
    # Optional: Print new ones as we find them
    if i % 50000 == 0:
        print(f"Rows scanned: {i} | Found so far: {unique_models}")

print("\n--- FINAL FOUND LABELS ---")
print(unique_models)
