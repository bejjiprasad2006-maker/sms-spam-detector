"""Download the SMS Spam Collection dataset.

Run:
    python download_dataset.py
"""

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile


DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "sms_spam_collection.zip"
RAW_TEXT_PATH = DATA_DIR / "SMSSpamCollection"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    if RAW_TEXT_PATH.exists():
        print(f"Dataset already exists at {RAW_TEXT_PATH}")
        return

    print("Downloading SMS Spam Collection dataset...")
    urlretrieve(DATA_URL, ZIP_PATH)

    print("Extracting dataset...")
    with ZipFile(ZIP_PATH, "r") as zip_file:
        zip_file.extractall(DATA_DIR)

    print(f"Done. Dataset saved to {RAW_TEXT_PATH}")


if __name__ == "__main__":
    main()
