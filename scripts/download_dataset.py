from pathlib import Path
from urllib.request import urlopen


DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "meenarapaka/Sentiment-Analysis-on-U.S.-Airline-Dataset/master/Tweets.csv"
)
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "Tweets.csv"


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATASET_URL, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"Dataset download failed with HTTP {response.status}")
        content = response.read()
    if not content.startswith(b"tweet_id,"):
        raise ValueError("Downloaded file does not look like the expected Tweets.csv dataset")
    OUTPUT_PATH.write_bytes(content)
    print(f"Downloaded dataset to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
