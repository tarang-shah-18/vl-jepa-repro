"""Extracts and saves vision features for CC3M subset."""

import os
import argparse
from pathlib import Path
import torch
from tqdm import tqdm
from PIL import Image

from vljepa.data import CC3MDataset
import yaml
from vljepa.train_utils import build_vision_tower
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/cc3m_100k")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    img_dir = data_dir / "images"
    out_dir = data_dir / "vision_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    with open("configs/train_vljepa_small.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["vision"]["pretrained"] = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vision_tower = build_vision_tower(cfg, device)
    vision_tower.eval()
    
    ds = CC3MDataset(data_dir=data_dir, transform=transform)
    
    print(f"Extracting vision features for {len(ds)} images...")
    CHUNK_SIZE = 1000
    chunk = []
    chunk_names = []
    
    with torch.no_grad():
        for i in tqdm(range(len(ds))):
            v, _ = ds[i]
            img_name = ds.df.iloc[i]["image"]
            
            # model expects [B, 3, 1, 384, 384] for video model taking 1 frame
            v_input = v.unsqueeze(0).unsqueeze(2).to(device)
            feat = vision_tower(v_input).squeeze(0)  # [seq_len, dim]
            
            chunk.append(feat.cpu())
            chunk_names.append(img_name)
            
            if len(chunk) == CHUNK_SIZE:
                chunk_idx = i // CHUNK_SIZE
                out_dict = {"features": torch.stack(chunk), "names": chunk_names}
                torch.save(out_dict, out_dir / f"features_chunk_{chunk_idx:04d}.pt")
                chunk = []
                chunk_names = []
                
        # Save remainder
        if chunk:
            out_dict = {"features": torch.stack(chunk), "names": chunk_names}
            torch.save(out_dict, out_dir / "features_chunk_final.pt")
            
if __name__ == "__main__":
    main()
