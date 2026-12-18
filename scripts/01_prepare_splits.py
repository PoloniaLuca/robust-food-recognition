import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==================== CONFIGURAZIONE ====================
SEED = 42
VAL_RATIO = 0.15          # 15% di train -> ~3.750 immagini di validation
TASK3_SHOTS = 10          # Task 3: esattamente 10 immagini per classe (1.010 totali)
VERIFY_IMAGES = True      # Controlla file corrotti (Cap. 6.6.2)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "my_food-101"
SPLITS_DIR = PROJECT_ROOT / "splits"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_txt_file(filename: str) -> Path:
    candidates = [
        DATA_ROOT / filename,
        PROJECT_ROOT / "data" / filename,
        PROJECT_ROOT / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Impossibile trovare '{filename}'. Cercato in: {[str(c) for c in candidates]}"
    )


def verify_single_image(img_path: Path):
    try:
        with Image.open(img_path) as im:
            im.verify()
        return None
    except Exception as e:
        return (str(img_path), str(e))


def collect_split_records(split_name: str, class_to_id: dict) -> list[dict]:
    split_dir = DATA_ROOT / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Cartella split mancante: {split_dir}")

    records = []
    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    found_classes = {d.name for d in class_dirs}
    expected_classes = set(class_to_id.keys())

    missing = expected_classes - found_classes
    extra = found_classes - expected_classes
    if missing or extra:
        raise ValueError(
            f"[{split_name}] Class mismatch! Missing={missing}, Extra={extra}"
        )

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        cls_id = class_to_id[cls_name]
        imgs = sorted(
            [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
        )
        for img_path in imgs:
            rel_path = img_path.relative_to(DATA_ROOT).as_posix()
            records.append(
                {
                    "rel_path": rel_path,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "filename": img_path.name,
                }
            )
    return records


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Carica classi e ingredienti
    classes_txt = find_txt_file("labels_classes.txt")
    ingredients_txt = find_txt_file("labels_ingredients_simplified.txt")

    classes = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_ingr_lines = [line.strip() for line in ingredients_txt.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(classes) == 101, f"Attese 101 classi, trovate {len(classes)}"
    assert len(raw_ingr_lines) == len(classes), (
        f"Mismatch righe: {len(classes)} classi vs {len(raw_ingr_lines)} righe ingredienti"
    )

    class_to_id = {c: i for i, c in enumerate(classes)}

    # 2. Pulizia e deduplica ingredienti per classe (Data Cleaning, Cap. 6.6.2)
    ingr_counter = Counter()
    class_to_ingredients = {}
    raw_total_tokens = 0
    clean_total_tokens = 0
    examples_with_dups = []

    for cls_name, line in zip(classes, raw_ingr_lines):
        tokens = [t.strip().lower() for t in line.split(",") if t.strip()]
        raw_total_tokens += len(tokens)
        # Deduplica preservando l'ordine
        dedup_tokens = list(dict.fromkeys(tokens))
        clean_total_tokens += len(dedup_tokens)
        if len(dedup_tokens) < len(tokens) and len(examples_with_dups) < 5:
            examples_with_dups.append((cls_name, len(tokens), len(dedup_tokens)))
        class_to_ingredients[cls_name] = dedup_tokens
        ingr_counter.update(dedup_tokens)

    vocab = sorted(ingr_counter.keys())
    ingr_to_id = {ing: idx for idx, ing in enumerate(vocab)}

    # Matrice binaria (101 x M)
    multihot_matrix = np.zeros((len(classes), len(vocab)), dtype=np.int64)
    for cls_name, ing_list in class_to_ingredients.items():
        cid = class_to_id[cls_name]
        for ing in ing_list:
            multihot_matrix[cid, ingr_to_id[ing]] = 1

    print("=== AUDIT INGREDIENTI ===")
    print(f"Token grezzi totali (con duplicati intra-classe): {raw_total_tokens}")
    print(f"Token puliti totali (deduplicati per classe):    {clean_total_tokens}")
    print(f"Vocabolario unico ingredienti:                   {len(vocab)}")
    print(f"Esempi classi con duplicati rimossi:             {examples_with_dups}")
    print(f"Top 15 ingredienti piu' frequenti:               {ingr_counter.most_common(15)}")
    rare_1 = [k for k, v in ingr_counter.items() if v == 1]
    print(f"Ingredienti che appaiono in 1 sola classe:       {len(rare_1)}")

    vocab_payload = {
        "classes": classes,
        "vocab": vocab,
        "ingr_to_id": ingr_to_id,
        "ingr_counts_across_classes": dict(ingr_counter.most_common()),
        "class_to_ingredients": class_to_ingredients,
        "multihot_matrix": multihot_matrix.tolist(),
    }
    (SPLITS_DIR / "ingredients_vocab.json").write_text(
        json.dumps(vocab_payload, indent=2), encoding="utf-8"
    )

    # 3. Raccolta immagini da train, test, test_degraded
    print("\n=== SCANSIONE CARTELLE ===")
    train_all = collect_split_records("train", class_to_id)
    test_clean = collect_split_records("test", class_to_id)
    test_degraded = collect_split_records("test_degraded", class_to_id)

    print(f"train:         {len(train_all)} immagini")
    print(f"test:          {len(test_clean)} immagini")
    print(f"test_degraded: {len(test_degraded)} immagini")

    # Verifica corrispondenza nomi tra test e test_degraded
    set_clean = {(r["class_name"], r["filename"]) for r in test_clean}
    set_deg = {(r["class_name"], r["filename"]) for r in test_degraded}
    if set_clean == set_deg:
        print("OK: test e test_degraded hanno esattamente gli stessi (classe, filename) 1-a-1.")
    else:
        print(
            f"ATTENZIONE: test e test_degraded differiscono! "
            f"Solo in clean={len(set_clean - set_deg)}, solo in deg={len(set_deg - set_clean)}"
        )

    # 4. Verifica integrita' file immagine
    if VERIFY_IMAGES:
        all_paths = [DATA_ROOT / r["rel_path"] for r in (train_all + test_clean + test_degraded)]
        print(f"\n=== VERIFICA INTEGRITA' ({len(all_paths)} immagini) ===")
        corrupted = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in tqdm(ex.map(verify_single_image, all_paths), total=len(all_paths)):
                if res is not None:
                    corrupted.append(res)
        print(f"Immagini corrotte trovate: {len(corrupted)}")
        if corrupted:
            (SPLITS_DIR / "corrupted_files.json").write_text(
                json.dumps(corrupted, indent=2), encoding="utf-8"
            )
            bad_set = {Path(c[0]).relative_to(DATA_ROOT).as_posix() for c in corrupted}
            train_all = [r for r in train_all if r["rel_path"] not in bad_set]
            test_clean = [r for r in test_clean if r["rel_path"] not in bad_set]
            test_degraded = [r for r in test_degraded if r["rel_path"] not in bad_set]

    # 5. Creazione split stratificati deterministici
    df_train_all = pd.DataFrame(train_all)
    df_test_clean = pd.DataFrame(test_clean)
    df_test_deg = pd.DataFrame(test_degraded)

    df_train, df_val = train_test_split(
        df_train_all,
        test_size=VAL_RATIO,
        stratify=df_train_all["class_id"],
        random_state=SEED,
    )
    df_train = df_train.sort_values(["class_id", "filename"]).reset_index(drop=True)
    df_val = df_val.sort_values(["class_id", "filename"]).reset_index(drop=True)

    # Task 3: esattamente 10 immagini/classe campionate DA df_train (zero leakage con val/test!)
    df_task3_10shot = (
    df_train.groupby("class_id", group_keys=False)
    .sample(n=TASK3_SHOTS, random_state=SEED)
    .reset_index(drop=True)
)

    cols = ["rel_path", "class_id", "class_name"]
    df_train[cols].to_csv(SPLITS_DIR / "train.csv", index=False)
    df_val[cols].to_csv(SPLITS_DIR / "val.csv", index=False)
    df_task3_10shot[cols].to_csv(SPLITS_DIR / "task3_10shot.csv", index=False)
    df_test_clean[cols].to_csv(SPLITS_DIR / "test_clean.csv", index=False)
    df_test_deg[cols].to_csv(SPLITS_DIR / "test_degraded.csv", index=False)

    print("\n=== SPLIT SALVATI IN splits/ ===")
    print(f"train.csv:         {len(df_train)} ({df_train['class_id'].value_counts().min()}-{df_train['class_id'].value_counts().max()} / classe)")
    print(f"val.csv:           {len(df_val)} ({df_val['class_id'].value_counts().min()}-{df_val['class_id'].value_counts().max()} / classe)")
    print(f"task3_10shot.csv:  {len(df_task3_10shot)} ({df_task3_10shot['class_id'].value_counts().unique().tolist()} / classe)")
    print(f"test_clean.csv:    {len(df_test_clean)}")
    print(f"test_degraded.csv: {len(df_test_deg)}")


if __name__ == "__main__":
    main()