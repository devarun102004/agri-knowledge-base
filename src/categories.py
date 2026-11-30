from pathlib import Path


CATEGORIES = (
    "fertilizer",
    "pgr",
    "herbicide",
    "insecticide",
    "bio-insecticide",
    "fungicide",
    "bio-fungicide",
)


def normalize_category(value: str) -> str:
    """Normalize a user-supplied category label to the stored form."""
    return "-".join(value.casefold().replace("_", " ").split())


def infer_category(source: str | Path) -> str | None:
    """Infer a document category from its source filename or path."""
    name = Path(source).name.casefold().replace("_", "-").replace(" ", "-")
    if "bio-fungicid" in name:
        return "bio-fungicide"
    if "bio-insecticid" in name:
        return "bio-insecticide"
    if "fungicid" in name:
        return "fungicide"
    if "insecticid" in name:
        return "insecticide"
    if "herbicid" in name:
        return "herbicide"
    if "pgr" in name or "plant-growth-regulator" in name:
        return "pgr"
    if "fertiliz" in name or "fertilis" in name:
        return "fertilizer"
    return None
