"""Map already licensed structured exports. No acquisition, NLP or time guessing."""

import argparse
from pathlib import Path

import yaml

from rotation.data import digest, normalize, read_table


def prepare(source, provider, mapping):
    kind = {"SEC": "events", "TNIC": "edges", "FNSPID": "news_versions"}[provider]
    spec = yaml.safe_load(mapping.read_text(encoding="utf8"))
    if (
        spec.get("authorized") is not True
        or not spec.get("license")
        or digest(source) != spec.get("sha256")
    ):
        raise ValueError("Verify license, authorization and input hash")
    if provider == "FNSPID" and spec.get("news_rights_resolved") is not True:
        raise ValueError("Original news rights unresolved")
    frame = read_table(source, rename=spec["rename"])
    if not frame.columns.is_unique:
        raise ValueError("ambiguous mapping")
    frame = normalize(kind, frame)
    destination = Path("data/raw") / (kind + ".parquet")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        frame.to_parquet(handle, index=False)
    return destination, digest(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("provider", choices=["SEC", "TNIC", "FNSPID"])
    cli.add_argument("source", type=Path)
    cli.add_argument("mapping", type=Path)
    args = cli.parse_args()
    print(*prepare(args.source, args.provider, args.mapping))
