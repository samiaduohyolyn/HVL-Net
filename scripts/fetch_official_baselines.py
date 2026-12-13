"""Fetch author-released baseline sources at the revisions pinned by EcoRegion.

External author sources are intentionally git-ignored. This script downloads
immutable GitHub commit archives, verifies their expected model files, and
writes a revision marker consumed by ``models.official_baselines``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.official_baselines import OFFICIAL_SOURCE_SPECS, default_official_source_root
from experiments.artifacts import timestamped


KEY_TO_METHOD = {spec.key: method for method, spec in OFFICIAL_SOURCE_SPECS.items()}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(KEY_TO_METHOD),
        default=sorted(KEY_TO_METHOD),
        help="Author repositories to fetch.",
    )
    parser.add_argument("--output-root", default=str(default_official_source_root()))
    parser.add_argument("--force", action="store_true", help="Replace an existing mismatched checkout.")
    parser.add_argument(
        "--accept-unlicensed-vistaformer",
        action="store_true",
        help=(
            "Acknowledge that the VistaFormer repository has no license file. "
            "The source is fetched only for local research and must not be redistributed."
        ),
    )
    return parser.parse_args()


def _safe_remove_target(target: Path, root: Path) -> None:
    resolved_target = target.resolve()
    resolved_root = root.resolve()
    if resolved_target.parent != resolved_root or resolved_target == resolved_root:
        raise RuntimeError(f"Refusing to remove path outside the official source root: {resolved_target}")
    if resolved_target.exists():
        shutil.rmtree(resolved_target)


def _safe_extract(archive: Path, destination: Path) -> Path:
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        members = handle.infolist()
        for member in members:
            candidate = (destination / member.filename).resolve()
            if destination_resolved != candidate and destination_resolved not in candidate.parents:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
        handle.extractall(destination)
    roots = sorted({member.filename.split("/", 1)[0] for member in members if member.filename})
    if len(roots) != 1:
        raise RuntimeError(f"Expected one archive root, found {roots}.")
    extracted_root = destination / roots[0]
    if not extracted_root.is_dir():
        raise RuntimeError(f"Archive root is missing: {extracted_root}")
    return extracted_root


def _existing_commit(target: Path) -> str:
    marker = target / ".official-source.json"
    if not marker.exists():
        return ""
    try:
        return str(json.loads(marker.read_text(encoding="utf-8")).get("commit", ""))
    except (OSError, ValueError, TypeError):
        return ""


def _fetch(method: str, output_root: Path, *, force: bool) -> Path:
    spec = OFFICIAL_SOURCE_SPECS[method]
    target = output_root / spec.key
    if target.exists() and _existing_commit(target).lower() == spec.commit.lower():
        missing = [relative for relative in spec.required_paths if not (target / relative).exists()]
        if not missing:
            print(timestamped(f"[{spec.key}] already pinned at {spec.commit}"))
            return target
    if target.exists() and not force:
        raise FileExistsError(
            f"{target} exists but is not a complete checkout of {spec.commit}; rerun with --force."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    archive_url = f"https://codeload.github.com/{spec.repository.removeprefix('https://github.com/')}/zip/{spec.commit}"
    with tempfile.TemporaryDirectory(prefix=f"ecoregion-{spec.key}-") as temp_value:
        temp = Path(temp_value)
        archive = temp / f"{spec.key}.zip"
        print(timestamped(f"[{spec.key}] downloading {archive_url}"))
        request = urllib.request.Request(archive_url, headers={"User-Agent": "EcoRegion-official-baseline-fetcher"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        extracted = _safe_extract(archive, temp / "extracted")
        missing = [relative for relative in spec.required_paths if not (extracted / relative).exists()]
        if missing:
            raise FileNotFoundError(f"Downloaded {spec.repository}@{spec.commit} is missing {missing}.")
        if target.exists():
            _safe_remove_target(target, output_root)
        shutil.copytree(extracted, target)

    marker = {
        "method": method,
        "key": spec.key,
        "repository": spec.repository,
        "commit": spec.commit,
        "license": spec.license,
        "paper": spec.paper,
        "doi": spec.doi,
    }
    (target / ".official-source.json").write_text(
        json.dumps(marker, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(timestamped(f"[{spec.key}] ready at {target}"))
    return target


def main() -> None:
    args = _parse_args()
    if "vistaformer" in args.methods and not args.accept_unlicensed_vistaformer:
        raise SystemExit(
            "VistaFormer has no license file in the pinned author repository. "
            "Pass --accept-unlicensed-vistaformer for local research use after reviewing this limitation."
        )
    output_root = Path(args.output_root).expanduser().resolve()
    for key in args.methods:
        _fetch(KEY_TO_METHOD[key], output_root, force=bool(args.force))


if __name__ == "__main__":
    main()
