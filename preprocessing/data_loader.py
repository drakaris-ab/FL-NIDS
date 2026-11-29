"""
preprocessing/data_loader.py
============================
FL-NIDS | Phase 3 (Data Preprocessing) | Stage 1: Dataset Loading and Consolidation

Purpose
-------
Load the 8 raw CIC-IDS2017 CSV files, check that they are consistent with each
other, tag every row with the file it came from, and merge everything into ONE
DataFrame.

What this module does NOT do (on purpose)
-----------------------------------------
No missing-value handling, no infinity replacement, no duplicate removal, no
negative-value handling, no feature selection, no scaling, no encoding and no
client splitting. Those belong to later stages. The raw CSV files are only ever
READ, never modified.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

# --------------------------------------------------------------------------- #
# Constants: facts we expect to be true about the dataset.
# Keeping them in one place means you change a number once, not in 10 places.
# --------------------------------------------------------------------------- #
EXPECTED_FILE_COUNT = 8            # number of original CSV files
EXPECTED_ORIGINAL_COLUMNS = 79     # columns in every raw file
EXPECTED_TOTAL_ROWS = 2_830_743    # rows after consolidation
EXPECTED_FINAL_COLUMNS = 80        # 79 original + 1 metadata column

# Name of the metadata column that stores each row's original filename.
# NOTE: the dataset already has its own attack-label column called "Label".
# We deliberately use a different name so the two are never confused.
SOURCE_COLUMN = "Source_File"

# Name of the merged CSV we save inside data/raw/ at the very end.
MERGED_FILENAME = "merged_dataset.csv"


# --------------------------------------------------------------------------- #
# 1. Locate the raw data directory
# --------------------------------------------------------------------------- #
def find_raw_data_dir(start: Optional[Union[str, Path]] = None) -> Path:
    """Find the `data/raw` folder by walking UP from a starting folder.

    Why: a hard-coded path like "C:/Users/me/project/data/raw" breaks on any
    other computer. Walking upward from this file works no matter where the
    project folder lives, and no matter whether you run the code from a
    notebook or from a terminal.
    """
    # Path(__file__) is this file; .resolve() makes it an absolute path;
    # .parent is the folder that contains it (preprocessing/).
    start_path = Path(start).resolve() if start else Path(__file__).resolve().parent

    # Check the start folder, then its parent, grandparent, ... up to the root.
    for folder in [start_path, *start_path.parents]:
        candidate = folder / "data" / "raw"
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"Could not find a 'data/raw' folder at or above: {start_path}. "
        "Check that your project has data/raw/ and the CSV files are inside it."
    )


# --------------------------------------------------------------------------- #
# 2. Discover and verify the CSV files
# --------------------------------------------------------------------------- #
def discover_csv_files(raw_dir: Path) -> List[Path]:
    """Return a sorted list of the original CSV files and verify there are 8."""
    # sorted() gives the same order on every computer (glob order is not
    # guaranteed). We skip our own merged file so it is never loaded as a
    # 9th "raw" file on a later run.
    csv_files = sorted(
        p for p in raw_dir.glob("*.csv") if p.name != MERGED_FILENAME
    )

    if len(csv_files) != EXPECTED_FILE_COUNT:
        found = "\n  ".join(p.name for p in csv_files) or "(none)"
        raise FileNotFoundError(
            f"Expected {EXPECTED_FILE_COUNT} CSV files in {raw_dir}, "
            f"found {len(csv_files)}:\n  {found}"
        )
    return csv_files


# --------------------------------------------------------------------------- #
# 3. Load ONE file
# --------------------------------------------------------------------------- #
def load_single_csv(csv_path: Path) -> pd.DataFrame:
    """Read one CSV and strip whitespace from its column names.

    CIC-IDS2017 column names often look like ' Destination Port' or ' Label'
    (note the leading space). Stripping them makes names consistent.
    Only the NAMES are touched, never the data values.
    """
    try:
        # low_memory=False -> read the whole file before guessing dtypes, so a
        # column does not get a mix of types (avoids DtypeWarning).
        df = pd.read_csv(csv_path, low_memory=False)
    except UnicodeDecodeError:
        # Some copies of the dataset are not UTF-8; latin-1 reads any byte.
        df = pd.read_csv(csv_path, low_memory=False, encoding="latin-1")

    df.columns = df.columns.str.strip()
    return df


# --------------------------------------------------------------------------- #
# 4. Validate columns, order and data types across all files
# --------------------------------------------------------------------------- #
def validate_schemas(frames: Dict[str, pd.DataFrame]) -> None:
    """Check every file has the same columns, same order, compatible dtypes.

    `frames` is a dict: {filename: DataFrame}.
    Raises ValueError on a real problem; prints a note for harmless dtype
    differences (e.g. int64 in one file, float64 in another).
    """
    names = list(frames)
    reference_name = names[0]
    reference_cols = list(frames[reference_name].columns)

    # Rule 1: each file must have exactly 79 columns.
    if len(reference_cols) != EXPECTED_ORIGINAL_COLUMNS:
        raise ValueError(
            f"{reference_name} has {len(reference_cols)} columns, "
            f"expected {EXPECTED_ORIGINAL_COLUMNS}."
        )

    for name in names[1:]:
        df = frames[name]
        cols = list(df.columns)

        # Rule 2: same column names (ignoring order first, to give a clear message).
        if set(cols) != set(reference_cols):
            missing = set(reference_cols) - set(cols)
            extra = set(cols) - set(reference_cols)
            raise ValueError(
                f"Column names differ in {name}. Missing: {sorted(missing)}; "
                f"unexpected: {sorted(extra)}."
            )

        # Rule 3: same column ORDER (list comparison is order-sensitive).
        if cols != reference_cols:
            raise ValueError(f"Column order differs in {name} vs {reference_name}.")

        # Rule 4: compatible dtypes.
        for col in reference_cols:
            ref_dtype, this_dtype = frames[reference_name][col].dtype, df[col].dtype
            if ref_dtype == this_dtype:
                continue
            both_numeric = (
                pd.api.types.is_numeric_dtype(ref_dtype)
                and pd.api.types.is_numeric_dtype(this_dtype)
            )
            if both_numeric:
                # Compatible: pandas will safely upcast (int -> float) on concat.
                print(f"  [note] '{col}': {ref_dtype} ({reference_name}) vs "
                      f"{this_dtype} ({name}) - compatible, will be upcast.")
            else:
                raise ValueError(
                    f"Incompatible dtypes for '{col}': {ref_dtype} in "
                    f"{reference_name} vs {this_dtype} in {name}."
                )


# --------------------------------------------------------------------------- #
# 5. Consolidate
# --------------------------------------------------------------------------- #
def consolidate(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Add the Source_File column to each DataFrame, then pd.concat them."""
    tagged = []
    for filename, df in frames.items():
        df[SOURCE_COLUMN] = filename      # same filename repeated for every row
        tagged.append(df)

    # ignore_index=True -> fresh row numbers 0..N-1 instead of 8 restarts at 0.
    combined = pd.concat(tagged, ignore_index=True)

    # 'category' stores each distinct filename once + small integer codes,
    # far cheaper than 2.8 million string pointers.
    combined[SOURCE_COLUMN] = combined[SOURCE_COLUMN].astype("category")
    return combined


def validate_final_shape(df: pd.DataFrame) -> None:
    """Confirm the consolidated DataFrame has the expected rows and columns."""
    rows, cols = df.shape
    if rows != EXPECTED_TOTAL_ROWS:
        raise ValueError(f"Row count is {rows:,}, expected {EXPECTED_TOTAL_ROWS:,}.")
    if cols != EXPECTED_FINAL_COLUMNS:
        raise ValueError(f"Column count is {cols}, expected {EXPECTED_FINAL_COLUMNS}.")


# --------------------------------------------------------------------------- #
# 6. Summary and saving
# --------------------------------------------------------------------------- #
def print_summary(df: pd.DataFrame) -> None:
    """Print a short, readable report about the consolidated dataset."""
    mem_mb = df.memory_usage(deep=True).sum() / 1024 ** 2
    print("\n" + "=" * 60)
    print("STAGE 1 SUMMARY - Dataset Loading and Consolidation")
    print("=" * 60)
    print(f"Rows               : {df.shape[0]:,}")
    print(f"Columns            : {df.shape[1]}  "
          f"({EXPECTED_ORIGINAL_COLUMNS} original + 1 '{SOURCE_COLUMN}')")
    print(f"Memory in RAM      : {mem_mb:,.0f} MB")
    print("\nRows per source file:")
    for name, count in df[SOURCE_COLUMN].value_counts().sort_index().items():
        print(f"  {name:<55} {count:>10,}")
    print("=" * 60)


def save_merged_csv(df: pd.DataFrame, raw_dir: Path) -> Path:
    """Write the consolidated DataFrame to data/raw/merged_dataset.csv.

    This creates a NEW file; the 8 original CSVs are not touched.
    index=False stops pandas from adding an extra 0,1,2,... index column.
    """
    out_path = raw_dir / MERGED_FILENAME
    print(f"\nSaving merged dataset to: {out_path}  (this can take a few minutes)")
    df.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / 1024 ** 2
    print(f"Saved. File size: {size_mb:,.0f} MB")
    return out_path


# --------------------------------------------------------------------------- #
# 7. The one function you call from the notebook
# --------------------------------------------------------------------------- #
def load_and_consolidate(
    raw_dir: Optional[Union[str, Path]] = None,
    save_csv: bool = False,
) -> pd.DataFrame:
    """Run the whole Stage 1 pipeline and return the consolidated DataFrame.

    Parameters
    ----------
    raw_dir  : optional path to the raw data folder. Auto-detected if omitted.
    save_csv : if True, also writes data/raw/merged_dataset.csv.
    """
    raw_path = Path(raw_dir).resolve() if raw_dir else find_raw_data_dir()
    print(f"Raw data directory: {raw_path}")

    csv_files = discover_csv_files(raw_path)
    print(f"Found {len(csv_files)} CSV files.")

    frames: Dict[str, pd.DataFrame] = {}
    for path in csv_files:
        df = load_single_csv(path)
        frames[path.name] = df
        print(f"  loaded {path.name:<55} {df.shape[0]:>9,} rows x {df.shape[1]} cols")

    print("\nValidating column names, order and data types ...")
    validate_schemas(frames)
    print("Schema validation passed.")

    combined = consolidate(frames)
    del frames  # release the 8 separate copies from RAM as soon as possible

    validate_final_shape(combined)
    print_summary(combined)

    if save_csv:
        save_merged_csv(combined, raw_path)

    return combined


if __name__ == "__main__":
    # Lets you test from a terminal:  python -m preprocessing.data_loader
    load_and_consolidate()