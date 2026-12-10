"""Download and extract the original NASA C-MAPSS FD002 dataset."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.utils.artifact_manager import save_json
from src.utils.logging_config import get_logger
from src.utils.paths import load_configs, resolve_path

logger = get_logger(__name__)


def _has_required_files(raw_dir: Path, required_files: list[str]) -> bool:
    return all((raw_dir / fname).exists() and (raw_dir / fname).stat().st_size > 0 for fname in required_files)


def _extract_fd002_from_zip(content: bytes, raw_dir: Path, required_files: list[str]) -> bool:
    """Extract required FD002 text files from CMAPSSData.zip bytes."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        members = zf.namelist()
        extracted = 0
        for req in required_files:
            matches = [m for m in members if Path(m).name == req and not m.endswith("/")]
            if not matches:
                return False
            target_path = raw_dir / req
            with zf.open(matches[0]) as src, target_path.open("wb") as dst:
                dst.write(src.read())
            extracted += 1
        return extracted == len(required_files)


def download_fd002_dataset(cfg: dict[str, Any] | None = None, force: bool = False) -> dict[str, Any]:
    """Download and verify the original NASA C-MAPSS FD002 files.

    Tries official NASA archive URLs first, then falls back to verified public mirrors
    only if official downloads are unreachable, recording the exact provenance.
    """
    if cfg is None:
        cfg = load_configs()["main"]

    raw_dir = resolve_path(cfg["paths"]["data_raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    req_map = cfg["dataset"]["required_files"]
    required_files = [req_map["train"], req_map["test"], req_map["rul"]]
    provenance_path = raw_dir / "dataset_source.json"

    if not force and _has_required_files(raw_dir, required_files):
        logger.info("All required FD002 files already present in %s", raw_dir)
        return {
            "status": "already_present",
            "raw_dir": str(raw_dir),
            "files": required_files,
        }

    headers = {"User-Agent": "Turbofan-RUL-Research-Project/1.0"}

    # 1. Try official NASA archives
    for url in cfg["dataset"].get("archive_urls", []):
        try:
            logger.info("Attempting official NASA archive download: %s", url)
            resp = requests.get(url, headers=headers, timeout=60)
            resp.raise_for_status()
            archive_path = raw_dir / "CMAPSSData.zip"
            archive_path.write_bytes(resp.content)
            if _extract_fd002_from_zip(resp.content, raw_dir, required_files):
                meta = {
                    "original_source": cfg["dataset"]["official_page"],
                    "download_url": url,
                    "source_type": "official_nasa_archive",
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "files": required_files,
                }
                save_json(meta, provenance_path)
                logger.info("Successfully downloaded and extracted FD002 from official NASA archive.")
                return meta
        except Exception as exc:
            logger.warning("Official archive download failed (%s): %s", url, exc)

    # 2. Fallback to verified public mirror (explicitly recorded)
    for base_url in cfg["dataset"].get("fallback_mirror_urls", []):
        try:
            logger.info("Attempting verified fallback mirror: %s", base_url)
            downloaded = []
            for fname in required_files:
                file_url = f"{base_url.rstrip('/')}/{fname}"
                resp = requests.get(file_url, headers=headers, timeout=60)
                resp.raise_for_status()
                (raw_dir / fname).write_bytes(resp.content)
                downloaded.append(file_url)
            if _has_required_files(raw_dir, required_files):
                meta = {
                    "original_source": cfg["dataset"]["official_page"],
                    "download_url": base_url,
                    "downloaded_file_urls": downloaded,
                    "source_type": "verified_public_mirror_fallback",
                    "note": "Official NASA archive was inaccessible; fetched unmodified raw FD002 files from verified mirror.",
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "files": required_files,
                }
                save_json(meta, provenance_path)
                logger.info("Successfully downloaded FD002 from fallback mirror: %s", base_url)
                return meta
        except Exception as exc:
            logger.warning("Fallback mirror failed (%s): %s", base_url, exc)

    raise RuntimeError(
        "Unable to download NASA C-MAPSS FD002 automatically. "
        f"Please manually download CMAPSSData.zip from {cfg['dataset']['official_page']} "
        f"and extract {required_files} into {raw_dir}."
    )
