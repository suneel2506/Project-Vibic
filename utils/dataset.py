"""
Dataset download, organization, and splitting utilities.
Handles GTZAN dataset acquisition via kagglehub.
"""

import os
import shutil
import logging
from pathlib import Path

from tqdm import tqdm

from utils.config import (
    DATA_DIR,
    GENRES_DIR,
    GENRES,
)

logger = logging.getLogger(__name__)


def download_gtzan():
    """
    Download the GTZAN dataset via kagglehub.
    Returns the path to the downloaded dataset.
    """
    try:
        import kagglehub
        logger.info("Downloading GTZAN dataset via kagglehub...")
        path = kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")
        logger.info(f"Dataset downloaded to: {path}")
        return Path(path)
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.info(
            "Please download the GTZAN dataset manually from:\n"
            "  https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification\n"
            f"  and extract it into: {DATA_DIR}"
        )
        raise


def _find_genres_folder(download_path: Path) -> Path:
    """
    Walk the downloaded directory tree to find the folder containing
    the 10 genre subfolders (blues, classical, ..., rock).
    """
    # Check common structures
    candidates = [
        download_path / "Data" / "genres_original",
        download_path / "genres_original",
        download_path / "genres",
        download_path,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            subdirs = {d.name for d in candidate.iterdir() if d.is_dir()}
            if subdirs.issuperset(set(GENRES)):
                return candidate

    # Deep search
    for root, dirs, _ in os.walk(download_path):
        root_path = Path(root)
        subdirs = {d for d in dirs}
        if subdirs.issuperset(set(GENRES)):
            return root_path

    raise FileNotFoundError(
        f"Could not find genre folders inside downloaded data at {download_path}"
    )


def organize_dataset(download_path: Path):
    """
    Copy/organize the genre audio files into our standard
    data/genres/<genre_name>/ structure.
    """
    if _is_dataset_ready():
        logger.info("Dataset already organized, skipping.")
        return

    source = _find_genres_folder(download_path)
    logger.info(f"Found genre folders at: {source}")

    for genre in GENRES:
        src_genre = source / genre
        dst_genre = GENRES_DIR / genre
        dst_genre.mkdir(parents=True, exist_ok=True)

        if not src_genre.exists():
            logger.warning(f"Genre folder not found: {src_genre}")
            continue

        audio_files = list(src_genre.glob("*.*"))
        logger.info(f"  {genre}: {len(audio_files)} files")

        for f in audio_files:
            dst_file = dst_genre / f.name
            if not dst_file.exists():
                shutil.copy2(f, dst_file)

    logger.info("Dataset organization complete.")


def _is_dataset_ready() -> bool:
    """Check if the dataset is already organized in our directory structure."""
    if not GENRES_DIR.exists():
        return False
    for genre in GENRES:
        genre_dir = GENRES_DIR / genre
        if not genre_dir.exists():
            return False
        wav_files = list(genre_dir.glob("*.wav")) + list(genre_dir.glob("*.au"))
        if len(wav_files) < 50:  # Expect ~100 per genre
            return False
    return True


def get_audio_files():
    """
    Scan genre folders and return a list of (filepath, label_index) tuples.
    """
    file_list = []
    for label_idx, genre in enumerate(GENRES):
        genre_dir = GENRES_DIR / genre
        if not genre_dir.exists():
            logger.warning(f"Genre directory missing: {genre_dir}")
            continue

        audio_files = sorted(
            list(genre_dir.glob("*.wav"))
            + list(genre_dir.glob("*.au"))
            + list(genre_dir.glob("*.mp3"))
        )
        for fp in audio_files:
            file_list.append((str(fp), label_idx))

    logger.info(f"Found {len(file_list)} audio files across {len(GENRES)} genres.")
    return file_list


def convert_to_wav(input_path: str, output_path: str) -> str:
    """
    Convert an audio file to WAV format using pydub.
    Returns the output path.
    """
    from pydub import AudioSegment

    suffix = Path(input_path).suffix.lower()
    format_map = {
        ".mp3": "mp3",
        ".flac": "flac",
        ".ogg": "ogg",
        ".m4a": "m4a",
        ".wma": "wma",
        ".au": "au",
    }

    fmt = format_map.get(suffix)
    if fmt is None:
        # Assume it's already WAV
        if input_path != output_path:
            shutil.copy2(input_path, output_path)
        return output_path

    try:
        audio = AudioSegment.from_file(input_path, format=fmt)
        audio.export(output_path, format="wav")
        logger.debug(f"Converted {input_path} → {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Failed to convert {input_path}: {e}")
        raise


def prepare_dataset():
    """
    Full dataset preparation pipeline:
    1. Download if needed
    2. Organize into genre folders
    3. Return file list
    """
    if _is_dataset_ready():
        logger.info("Dataset is already prepared.")
    else:
        download_path = download_gtzan()
        organize_dataset(download_path)

        if not _is_dataset_ready():
            raise RuntimeError(
                "Dataset preparation failed. "
                "Please ensure the GTZAN dataset is correctly placed in "
                f"{GENRES_DIR} with subfolders for each genre."
            )

    return get_audio_files()
