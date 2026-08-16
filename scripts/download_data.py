"""Downloads a small subset of CC3M for local training.

Uses the Hugging Face `datasets` library to fetch image-text pairs.
Because standard conceptual_captions only provides URLs, we use a
dataset that includes the actual images for simplicity, or download
URLs in parallel.

For this reproducible scale-down, we will use a small dataset like
'conceptual_captions' and fetch the images, saving to a local directory.
"""

import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request
from tqdm import tqdm
from datasets import load_dataset
import pandas as pd

def download_image(url: str, save_path: str, timeout: int = 5):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=timeout) as response, open(save_path, 'wb') as out_file:
            out_file.write(response.read())
        return True
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data/cc3m_100k")
    parser.add_argument("--num_samples", type=int, default=100000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading conceptual_captions dataset to fetch {args.num_samples} samples...")
    # Fetching a bit more than num_samples to account for dead links
    ds = load_dataset("google-research-datasets/conceptual_captions", split=f"train[:{args.num_samples * 2}]")

    print(f"Downloading images to {img_dir}...")
    valid_samples = []
    
    def process_item(idx, item):
        img_name = f"{idx:08d}.jpg"
        img_path = img_dir / img_name
        success = download_image(item["image_url"], str(img_path))
        if success:
            return {"image": img_name, "caption": item["caption"]}
        return None

    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = []
        for idx, item in enumerate(ds):
            futures.append(executor.submit(process_item, idx, item))
            
        for future in tqdm(futures, total=len(futures)):
            res = future.result()
            if res is not None:
                valid_samples.append(res)
                if len(valid_samples) >= args.num_samples:
                    # We have enough, cancel the rest
                    break

    df = pd.DataFrame(valid_samples)
    csv_path = out_dir / "captions.csv"
    df.to_csv(csv_path, index=False)
    print(f"Successfully downloaded {len(df)} images and saved captions to {csv_path}.")


if __name__ == "__main__":
    main()
