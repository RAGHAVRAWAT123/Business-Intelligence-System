"""Download and validate the public Olist Brazilian E-Commerce dataset."""

from pathlib import Path
import shutil
import sys

from backend.olist_dataset import (
    EXPECTED_FILES,
    TABLES,
    DatasetValidationError,
    count_csv_rows,
    validate_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
KAGGLE_DATASET = "olistbr/brazilian-ecommerce"


def download_dataset(data_dir: Path = RAW_DATA_DIR) -> dict[str, Path]:
    """Ensure the nine dataset CSVs exist locally, downloading only if needed."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / filename).is_file() for filename in EXPECTED_FILES):
        return validate_dataset(data_dir)

    try:
        import kagglehub
        from kagglehub.exceptions import (
            BackendError,
            CredentialError,
            DataCorruptionError,
            KaggleApiHTTPError,
            KaggleEnvironmentError,
            NotFoundError,
            UnauthenticatedError,
            UserCancelledError,
        )
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Install the Phase 1 requirements first."
        ) from exc

    try:
        downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except (
        BackendError,
        CredentialError,
        DataCorruptionError,
        KaggleApiHTTPError,
        KaggleEnvironmentError,
        NotFoundError,
        OSError,
        UnauthenticatedError,
        UserCancelledError,
        ValueError,
    ) as exc:
        raise RuntimeError(
            "KaggleHub could not download the Olist dataset. Check internet "
            "access and Kaggle authentication, then retry."
        ) from exc

    source_paths = validate_dataset(downloaded_dir)
    sources_by_filename = {path.name: path for path in source_paths.values()}
    for filename in EXPECTED_FILES:
        shutil.copy2(sources_by_filename[filename], data_dir / filename)
    return validate_dataset(data_dir)


def main() -> int:
    try:
        paths = download_dataset()
        print("Olist dataset files:")
        for table in TABLES:
            print(
                f"  {table.filename}: "
                f"{count_csv_rows(paths[table.table_name]):,} rows"
            )
    except (DatasetValidationError, OSError, RuntimeError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
