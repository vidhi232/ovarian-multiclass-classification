from pathlib import Path
import shutil
import kagglehub

from src.config import RAW_DIR


def download_dataset():
    """
    Downloads the Kaggle dataset to local cache and copies it into dataset/raw.
    """
    dataset_handle = "bitsnpieces/ovarian-cancer-and-subtypes-dataset-histopathology"

    print("Downloading dataset from Kaggle...")
    downloaded_path = kagglehub.dataset_download(dataset_handle)
    downloaded_path = Path(downloaded_path)

    print(f"Downloaded to Kaggle cache: {downloaded_path}")

    # Copy contents from cache location into our project dataset/raw folder
    for item in downloaded_path.iterdir():
        destination = RAW_DIR / item.name
        if destination.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)

    print(f"Dataset copied into project folder: {RAW_DIR}")


if __name__ == "__main__":
    download_dataset()