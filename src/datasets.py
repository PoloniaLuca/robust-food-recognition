import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(is_train: bool, img_size: int = 224):
    """
    Pipeline standard (Cap. 6.7.1, Fig. 6.12):
    - Training: RandomResizedCrop + Flip + lieve rotazione (nessuna distorsione colore in Task 1)
    - Val/Test: deterministico Resize(256) + CenterCrop(224)
    """
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        resize_dim = int(img_size * 256 / 224)
        return transforms.Compose([
            transforms.Resize(resize_dim),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class FoodDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        vocab_json: Path,
        transform=None,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform

        vocab_data = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        self.classes = vocab_data["classes"]
        self.vocab = vocab_data["vocab"]
        # Matrice (101, 227) float32 per multi-label / dual-head
        self.multihot_matrix = np.array(vocab_data["multihot_matrix"], dtype=np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_root / row["rel_path"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        class_id = int(row["class_id"])
        ingr_vec = torch.from_numpy(self.multihot_matrix[class_id])
        return img, class_id, ingr_vec


def compute_ingr_pos_weight(train_csv: Path, vocab_json: Path, max_clip: float = 20.0) -> torch.Tensor:
    """
    Calcola pos_weight = (#negativi / #positivi) per ciascun ingrediente SOLO sul training set
    (zero data leakage!) per mitigare lo sbilanciamento dei 122 ingredienti rari.
    """
    df = pd.read_csv(train_csv)
    vocab_data = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    mat = np.array(vocab_data["multihot_matrix"], dtype=np.float32)  # (101, M)

    class_ids = df["class_id"].values
    pos_counts = mat[class_ids].sum(axis=0)  # (M,)
    total = len(df)
    neg_counts = total - pos_counts
    pos_weight = neg_counts / np.maximum(pos_counts, 1.0)
    pos_weight = np.clip(pos_weight, 1.0, max_clip)
    return torch.tensor(pos_weight, dtype=torch.float32)