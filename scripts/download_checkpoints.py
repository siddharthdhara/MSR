"""Restore the two external checkpoints to their expected project paths."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "siddharthdhara17/msr"
REVISION = "ef7a71a9fab6c432d2d67e179846527f766e781c"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="Hugging Face revision (default: verified checkpoint commit)")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text())
    for name, expected in manifest.items():
        target = ROOT / name
        if target.is_file() and target.stat().st_size == expected["size"] and sha256(target) == expected["sha256"]:
            print(f"Verified existing {name}")
            continue
        path = Path(hf_hub_download(repo_id=REPO_ID, filename=name, revision=args.revision, local_dir=ROOT))
        if path.stat().st_size != expected["size"] or sha256(path) != expected["sha256"]:
            raise SystemExit(f"Checkpoint verification failed: {name}")
        print(f"Downloaded and verified {name}")


if __name__ == "__main__":
    main()
