import argparse
import json

from config.settings import DEFAULT_QDRANT_COLLECTION
from src.qdrant_store import QdrantStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List indexed pesticide categories available for a crop."
    )
    parser.add_argument("crop", help="Exact crop name, for example Tomato")
    parser.add_argument("--collection", default=DEFAULT_QDRANT_COLLECTION)
    args = parser.parse_args()

    store = QdrantStore(collection_name=args.collection)
    categories = store.categories_for_crop(args.crop)
    print(json.dumps({"crop": args.crop, "categories": categories}, indent=2))


if __name__ == "__main__":
    main()
