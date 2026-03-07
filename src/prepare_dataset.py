from pathlib import Path
import random
import shutil

from src.config import RAW_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, SEED

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_class_folders(raw_root: Path):
    class_folders = []

    for path in raw_root.rglob("*"):
        if path.is_dir():
            has_images = any(
                file.suffix.lower() in IMAGE_EXTENSIONS
                for file in path.iterdir()
                if file.is_file()
            )
            if has_images:
                class_folders.append(path)

    return class_folders


def clear_processed_dirs():
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        if split_dir.exists():
            for item in split_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()


def split_and_copy_files(class_folder: Path, class_name: str):
    images = [
        p for p in class_folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    images.sort()

    random.seed(SEED)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_SPLIT)
    val_end = train_end + int(total * VAL_SPLIT)

    train_files = images[:train_end]
    val_files = images[train_end:val_end]
    test_files = images[val_end:]

    split_map = {
        TRAIN_DIR / class_name: train_files,
        VAL_DIR / class_name: val_files,
        TEST_DIR / class_name: test_files
    }

    for target_dir, files in split_map.items():
        target_dir.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copy2(file, target_dir / file.name)

    print(f"{class_name}: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")


def main():
    if abs((TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT) - 1.0) > 1e-6:
        raise ValueError("Train/Val/Test split must sum to 1.0")

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw dataset folder not found: {RAW_DIR}")

    class_folders = find_class_folders(RAW_DIR)

    if not class_folders:
        raise FileNotFoundError("No class folders with images were found inside dataset/raw")

    clear_processed_dirs()

    print("Detected class folders:")
    used_names = set()

    for folder in class_folders:
        class_name = folder.name.strip().replace(" ", "_")
        original_name = class_name
        counter = 1
        while class_name in used_names:
            class_name = f"{original_name}_{counter}"
            counter += 1
        used_names.add(class_name)

        print(f" - {folder} -> {class_name}")
        split_and_copy_files(folder, class_name)

    print("\nDataset prepared successfully.")
    print(f"Train folder: {TRAIN_DIR}")
    print(f"Val folder:   {VAL_DIR}")
    print(f"Test folder:  {TEST_DIR}")


if __name__ == "__main__":
    main()