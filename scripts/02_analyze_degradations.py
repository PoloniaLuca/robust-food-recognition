import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ==================== CONFIGURAZIONE ====================
SEED = 42
SAMPLES_PER_CLASS = 5  # 5 * 101 = 505 immagini per split (veloce: ~15-25 sec)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "my_food-101"
SPLITS_DIR = PROJECT_ROOT / "splits"
OUT_DIR = PROJECT_ROOT / "outputs" / "eda"


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def estimate_nle_noise(gray_f32: np.ndarray) -> float:
    """
    Noise Level Estimation (NLE) ispirata al Cap. 4.15.2 / 4.17.8 degli appunti:
    stima la deviazione standard del rumore nelle aree piatte (basso gradiente)
    scartando i bordi/texture forti e le zone bruciate/nere da clipping.
    """
    # Residuo passa-alto (operatore di Immerkaer 3x3)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    residual = cv2.filter2D(gray_f32, -1, kernel)

    # Magnitudine del gradiente (Sobel) per individuare aree piatte
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)

    # Scarta pixel clippati (<= 5 o >= 250)
    valid = (gray_f32 > 5.0) & (gray_f32 < 250.0)
    if np.sum(valid) < 100:
        valid = np.ones_like(gray_f32, dtype=bool)

    # Prendi il 20% piu' piatto tra i pixel non clippati
    thresh = np.percentile(grad_mag[valid], 20)
    flat_mask = valid & (grad_mag <= thresh)
    if np.sum(flat_mask) < 50:
        flat_mask = valid

    # Fattore di normalizzazione di Immerkaer per sigma del rumore AWGN
    sigma_est = np.mean(np.abs(residual[flat_mask])) * np.sqrt(np.pi / 2.0) / 6.0
    return float(sigma_est)


def compute_image_stats(img_rgb: np.ndarray) -> dict:
    # Luminanza Y (YCrCb) e spazio percettivo CIELAB
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # In OpenCV uint8->LAB: a* = L_a - 128, b* = L_b - 128
    a_star = lab[:, :, 1] - 128.0
    b_star = lab[:, :, 2] - 128.0

    # Color cast magnitude (distanza cromatica della media dal neutro a*=b*=0)
    color_cast_lab = float(np.sqrt(np.mean(a_star) ** 2 + np.mean(b_star) ** 2))

    # Nitidezza / Blur: varianza del Laplaciano (su risoluzione standardizzata per equita')
    y_resized = cv2.resize(y, (256, 256), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(y_resized, cv2.CV_32F).var())

    # Stima rumore NLE su aree piatte
    noise_sigma = estimate_nle_noise(y_resized)

    # Percentuale di pixel quasi neri o quasi saturi (clipping)
    pct_dark = float(np.mean(y <= 10.0) * 100.0)
    pct_bright = float(np.mean(y >= 245.0) * 100.0)

    return {
        "width": img_rgb.shape[1],
        "height": img_rgb.shape[0],
        "brightness_mean": float(np.mean(y)),
        "contrast_std": float(np.std(y)),
        "color_cast_lab": color_cast_lab,
        "mean_a_star": float(np.mean(a_star)),
        "mean_b_star": float(np.mean(b_star)),
        "laplacian_var": lap_var,
        "noise_nle_sigma": noise_sigma,
        "pct_dark": pct_dark,
        "pct_bright": pct_bright,
    }


def analyze_split(df: pd.DataFrame, split_label: str) -> pd.DataFrame:
    sampled = pd.concat(
    [g.sample(n=min(SAMPLES_PER_CLASS, len(g)), random_state=SEED) for _, g in df.groupby("class_id")],
    ignore_index=True,
)
    rows = []
    for _, row in tqdm(sampled.iterrows(), total=len(sampled), desc=f"Analisi {split_label}"):
        img = load_rgb(DATA_ROOT / row["rel_path"])
        stats = compute_image_stats(img)
        stats["split"] = split_label
        stats["class_name"] = row["class_name"]
        rows.append(stats)
    return pd.DataFrame(rows)


def save_visual_grid(df_clean_sample: pd.DataFrame, df_deg: pd.DataFrame, n_pairs: int = 8):
    """
    Se test_clean e test_degraded condividono i nomi file, mostra coppie esatte (solo per ispezione visiva umana!).
    Altrimenti mostra esempi affiancati della stessa classe tra train e test_degraded.
    """
    deg_lookup = {(r["class_name"], Path(r["rel_path"]).name): r["rel_path"] for _, r in df_deg.iterrows()}
    picked = df_clean_sample.sample(n=min(n_pairs, len(df_clean_sample)), random_state=SEED)

    fig, axes = plt.subplots(n_pairs, 2, figsize=(8, 3.2 * n_pairs))
    if n_pairs == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, (_, row) in enumerate(picked.iterrows()):
        cls_name = row["class_name"]
        fname = Path(row["rel_path"]).name
        clean_img = load_rgb(DATA_ROOT / row["rel_path"])

        if (cls_name, fname) in deg_lookup:
            deg_rel = deg_lookup[(cls_name, fname)]
            deg_title = f"DEGRADED: {cls_name}/{fname}"
        else:
            deg_rel = df_deg[df_deg["class_name"] == cls_name].iloc[0]["rel_path"]
            deg_title = f"DEGRADED (same class): {cls_name}"

        deg_img = load_rgb(DATA_ROOT / deg_rel)

        axes[i, 0].imshow(clean_img)
        axes[i, 0].set_title(f"CLEAN: {cls_name}", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(deg_img)
        axes[i, 1].set_title(deg_title, fontsize=9)
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "visual_grid_clean_vs_degraded.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(SPLITS_DIR / "train.csv")
    df_test_clean = pd.read_csv(SPLITS_DIR / "test_clean.csv")
    df_test_deg = pd.read_csv(SPLITS_DIR / "test_degraded.csv")

    # Statistiche confrontando TRAIN (riferimento pulito) vs TEST_DEGRADED
    stats_train = analyze_split(df_train, "train_clean")
    stats_deg = analyze_split(df_test_deg, "test_degraded")
    df_all = pd.concat([stats_train, stats_deg], ignore_index=True)
    df_all.to_csv(OUT_DIR / "degradation_sample_stats.csv", index=False)

    # Summary numerico
    metrics = [
        "brightness_mean",
        "contrast_std",
        "color_cast_lab",
        "laplacian_var",
        "noise_nle_sigma",
        "pct_dark",
        "pct_bright",
    ]
    summary = {}
    print("\n=== CONFRONTO STATISTICHE (Mediana [10°-90° percentile]) ===")
    for m in metrics:
        tr = stats_train[m]
        dg = stats_deg[m]
        summary[m] = {
            "train_median": float(tr.median()),
            "train_p10_p90": [float(tr.quantile(0.10)), float(tr.quantile(0.90))],
            "degraded_median": float(dg.median()),
            "degraded_p10_p90": [float(dg.quantile(0.10)), float(dg.quantile(0.90))],
        }
        print(
            f"{m:18s} | Train: {tr.median():7.2f} [{tr.quantile(0.10):6.2f}, {tr.quantile(0.90):6.2f}]"
            f"  ||  Degraded: {dg.median():7.2f} [{dg.quantile(0.10):6.2f}, {dg.quantile(0.90):6.2f}]"
        )

    (OUT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot distribuzioni
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    plot_specs = [
        ("brightness_mean", "Luminanza Media (Y)"),
        ("contrast_std", "Contrasto (Std di Y)"),
        ("color_cast_lab", "Color Cast CIELAB sqrt(a*^2 + b*^2)"),
        ("laplacian_var", "Nitidezza (Var Laplaciano, log scale)"),
        ("noise_nle_sigma", "Rumore Stimato NLE (sigma)"),
        ("pct_dark", "% Pixel Sottoesposti (Y <= 10)"),
    ]
    for ax, (col, title) in zip(axes.flat, plot_specs):
        vals_tr = stats_train[col].values
        vals_dg = stats_deg[col].values
        if col == "laplacian_var":
            vals_tr = np.log10(vals_tr + 1.0)
            vals_dg = np.log10(vals_dg + 1.0)
            title = "Log10(Var Laplaciano + 1) [Blur]"
        ax.hist(vals_tr, bins=30, alpha=0.55, density=True, label="Train (Clean)")
        ax.hist(vals_dg, bins=30, alpha=0.55, density=True, label="Test Degraded")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "degradation_distributions.png", dpi=150)
    plt.close(fig)

    # Griglia visiva per ispezione umana
    save_visual_grid(df_test_clean, df_test_deg, n_pairs=8)
    print(f"\nGrafici salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()