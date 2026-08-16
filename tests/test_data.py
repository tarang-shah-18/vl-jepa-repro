"""Tests for Data Pipeline (Phase 3)."""

import os
from pathlib import Path
import pytest
import torch
import pandas as pd
from PIL import Image

from vljepa.data import CC3MDataset, cc3m_collate_fn

@pytest.fixture
def mock_cc3m_dir(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    
    # create dummy images
    Image.new("RGB", (384, 384)).save(img_dir / "00000000.jpg")
    Image.new("RGB", (384, 384)).save(img_dir / "00000001.jpg")
    
    # create dummy csv
    df = pd.DataFrame({
        "image": ["00000000.jpg", "00000001.jpg"],
        "caption": ["A dog", "A cat"]
    })
    df.to_csv(tmp_path / "captions.csv", index=False)
    
    return tmp_path

def test_cc3m_dataset(mock_cc3m_dir):
    ds = CC3MDataset(data_dir=mock_cc3m_dir)
    assert len(ds) == 2
    
    v, t = ds[0]
    assert isinstance(v, Image.Image)
    assert t == "A dog"

def test_cc3m_collate_fn():
    # Mocking features since images need transform to be tensors
    batch = [
        (torch.randn(3, 384, 384), torch.tensor([101, 102])),
        (torch.randn(3, 384, 384), torch.tensor([103, 104]))
    ]
    v, ids, mask = cc3m_collate_fn(batch)
    
    assert v.shape == (2, 3, 384, 384)
    assert ids.shape == (2, 2)
    assert mask.shape == (2, 2)
    assert (mask == 1).all()
