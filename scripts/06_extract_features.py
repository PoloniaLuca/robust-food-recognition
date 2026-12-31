import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.task3_features import extract_color_features, extract_lbp_features


def process_one(args_tuple):
    img_path, apply_awb = args_tuple
    with Image.open(img_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    f_col = extract_color_features(rgb, apply_awb=apply_awb)
    f_lbp = extract_lbp_features(rgb)
    return f_col, f_lbp


def extract_csv(csv_path: Path, data_root: Path, apply_awb: bool, workers: int = 8):
    df = pd.read_csv(csv_path)
    tasks = [(data_root / rel, apply_awb) for rel in df["rel_path"]]
    cols, lbps = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f_col, f_lbp in tqdm(ex.map(process_one, tasks), total=len(tasks), desc=csv_path.stem):
            cols.append(f_col)
            lbps.append(f_lbp)
    return (
        np.stack(cols).astype(np.float32),
        np.stack(lbps).astype(np.float32),
        df["class_id"].values.astype(np.int64),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data" / "my_food-101"))
    parser.add_argument("--no-awb", action="store_true", help="Disabilita Shades of Gray prima del colore")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    splits_dir = PROJECT_ROOT / "splits"
    out_dir = PROJECT_ROOT / "outputs" / "task3" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_awb = not args.no_awb
    results = {}
    for key, csv_name in [
        ("train10", "task3_10shot.csv"),
        ("test_deg", "test_degraded.csv"),
        ("test_clean", "test_clean.csv"),
    ]:
        X_col, X_lbp, y = extract_csv(splits_dir / csv_name, data_root, apply_awb, args.workers)
        results[f"X_col_{key}"] = X_col
        results[f"X_lbp_{key}"] = X_lbp
        results[f"y_{key}"] = y

    tag = "awb" if apply_awb else "raw"
    out_path = out_dir / f"handcrafted_{tag}.npz"
    np.savez_compressed(out_path, **results)
    print(f"Salvato in: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()