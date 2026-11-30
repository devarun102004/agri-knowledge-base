from collections import defaultdict

from config.settings import DEFAULT_QDRANT_COLLECTION
from src.categories import infer_category
from src.qdrant_store import QdrantStore


def main() -> None:
    store = QdrantStore(collection_name=DEFAULT_QDRANT_COLLECTION)
    offset = None
    counts: dict[str, int] = defaultdict(int)
    while True:
        points, offset = store.client.scroll(
            collection_name=store.collection_name,
            limit=256,
            with_payload=["source", "title"],
            with_vectors=False,
            offset=offset,
        )
        by_category: dict[str, list[str | int]] = defaultdict(list)
        for point in points:
            payload = point.payload or {}
            source = payload.get("source") or payload.get("title") or ""
            category = infer_category(str(source))
            if category:
                by_category[category].append(point.id)
        for category, point_ids in by_category.items():
            store.client.set_payload(
                collection_name=store.collection_name,
                payload={"category": category},
                points=point_ids,
                wait=True,
            )
            counts[category] += len(point_ids)
        if offset is None:
            break
    for category, count in sorted(counts.items()):
        print(f"{category}: updated {count} points")


if __name__ == "__main__":
    main()
