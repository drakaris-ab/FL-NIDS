"""
preprocessing/data_validator.py
===============================
FL-NIDS | Phase 3 (Data Preprocessing) | Stage 2: Data Type Validation

Purpose
-------
Take the consolidated DataFrame produced by Stage 1 and CHECK (not change) that:
  * all 80 expected columns are present, none removed, none renamed
  * the 78 feature columns have numeric data types
  * `Label` (the target) is text/categorical
  * `Source_File` (metadata) is text/categorical
  * no numeric feature is secretly stored as text (object dtype)

This module is READ-ONLY. It never converts a column, edits a value, fills
missing values, replaces infinities, removes duplicates, scales, encodes,
selects features or splits data. It prints a report and hands back the very
same DataFrame it received.
"""

from typing import Dict, List, Tuple

import pandas as pd
from pandas.api import types as ptypes

# --------------------------------------------------------------------------- #
# Constants: what we EXPECT the dataset to look like
# --------------------------------------------------------------------------- #
LABEL_COLUMN = "Label"            # the attack/benign target
SOURCE_COLUMN = "Source_File"     # metadata added in Stage 1
EXPECTED_FEATURE_COUNT = 78
EXPECTED_TOTAL_COLUMNS = 80       # 78 features + Label + Source_File
EXPECTED_SOURCE_FILES = 8         # one distinct value per raw CSV

# The 78 CIC-IDS2017 feature names (whitespace already stripped in Stage 1),
# in their original order. "Fwd Header Length.1" is the second copy of
# "Fwd Header Length" that pandas renames automatically when reading the CSV.
EXPECTED_FEATURE_COLUMNS: Tuple[str, ...] = (
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets",
    "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
)

# Safety net: if someone edits the list above by mistake, fail immediately.
if len(EXPECTED_FEATURE_COLUMNS) != EXPECTED_FEATURE_COUNT:
    raise RuntimeError(
        f"EXPECTED_FEATURE_COLUMNS has {len(EXPECTED_FEATURE_COLUMNS)} names, "
        f"expected {EXPECTED_FEATURE_COUNT}."
    )

EXPECTED_COLUMNS: Tuple[str, ...] = EXPECTED_FEATURE_COLUMNS + (LABEL_COLUMN, SOURCE_COLUMN)

# The three possible outcomes for any check.
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# --------------------------------------------------------------------------- #
# 1. Column presence: nothing removed, renamed, duplicated or added
# --------------------------------------------------------------------------- #
def check_column_presence(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Compare the DataFrame's column names with the 80 expected names.

    Returns a list of (status, message) pairs. An empty list means all good.
    """
    issues: List[Tuple[str, str]] = []
    actual = list(df.columns)

    if len(actual) != EXPECTED_TOTAL_COLUMNS:
        issues.append((FAIL, f"Found {len(actual)} columns, expected {EXPECTED_TOTAL_COLUMNS}."))

    missing = [c for c in EXPECTED_COLUMNS if c not in actual]
    unexpected = [c for c in actual if c not in EXPECTED_COLUMNS]
    duplicated = df.columns[df.columns.duplicated()].tolist()

    if missing:
        issues.append((FAIL, f"Missing expected columns: {missing}"))
    if unexpected:
        issues.append((WARN, f"Unexpected extra columns: {unexpected}"))
    if duplicated:
        issues.append((FAIL, f"Duplicate column names: {duplicated}"))

    # A renamed column shows up as 'missing' + 'unexpected'. If the only
    # difference is stray spaces, tell the user that directly.
    stripped_unexpected = {c.strip() for c in unexpected if isinstance(c, str)}
    if stripped_unexpected & set(missing):
        issues.append((WARN, "Some column names have leading/trailing spaces "
                             "(Stage 1 should have stripped them)."))

    # Order is only a WARN: the data is fine, but order is normally preserved.
    if not missing and not unexpected and not duplicated and actual != list(EXPECTED_COLUMNS):
        issues.append((WARN, "All columns present, but their ORDER differs from the original."))

    return issues


# --------------------------------------------------------------------------- #
# 2. Per-column type checks (each returns (status, note))
# --------------------------------------------------------------------------- #
def describe_unparseable_values(series: pd.Series) -> str:
    """For an object-typed 'numeric' column, explain what is in it.

    pd.to_numeric(..., errors="coerce") builds a NEW temporary Series; the
    DataFrame itself is not touched. Values that cannot become numbers turn
    into NaN there, so (NaN in result) AND (not NaN in original) = bad value.
    """
    converted = pd.to_numeric(series, errors="coerce")
    bad_mask = converted.isna() & series.notna()
    bad_count = int(bad_mask.sum())

    if bad_count == 0:
        return ("object dtype, but every value looks numeric "
                "(a type-conversion problem happened upstream)")
    examples = series[bad_mask].unique()[:3].tolist()
    return f"object dtype; {bad_count:,} values are not numeric, e.g. {examples}"


def check_feature_column(series: pd.Series) -> Tuple[str, str]:
    """A feature must have a numeric dtype (int or float)."""
    dtype = series.dtype

    # bool and complex count as 'numeric' in pandas but are not what we expect.
    if ptypes.is_bool_dtype(dtype) or ptypes.is_complex_dtype(dtype):
        return WARN, f"dtype '{dtype}' is not a normal int/float type"
    if ptypes.is_numeric_dtype(dtype):
        return PASS, ""
    if ptypes.is_object_dtype(dtype) or ptypes.is_string_dtype(dtype):
        return FAIL, describe_unparseable_values(series)
    return FAIL, f"unexpected dtype '{dtype}' for a numeric feature"


def check_text_column(series: pd.Series) -> Tuple[str, str]:
    """Label / Source_File must hold text (object, string or category of text)."""
    dtype = series.dtype

    # A numeric dtype here means the text was converted by mistake.
    if ptypes.is_numeric_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype):
        return FAIL, f"numeric dtype '{dtype}', expected text/categorical"

    # infer_dtype looks at the actual values and says what they are
    # ("string", "mixed", "integer", ...). For a category column we look at
    # its (few) categories, which is much faster.
    values = series.cat.categories if isinstance(dtype, pd.CategoricalDtype) else series
    inferred = ptypes.infer_dtype(values, skipna=True)

    if inferred == "string":
        return PASS, ""
    if inferred == "empty":
        return FAIL, "column contains no values"
    return FAIL, f"values are not all text (inferred type: '{inferred}')"


# --------------------------------------------------------------------------- #
# 3. Build one report row for every column
# --------------------------------------------------------------------------- #
def build_column_rows(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Check each column in the DataFrame and return report rows (dicts)."""
    rows: List[Dict[str, str]] = []
    feature_names = set(EXPECTED_FEATURE_COLUMNS)

    # enumerate + iloc: we pick columns by POSITION, so even a duplicated
    # column name cannot crash the loop (df["name"] would return 2 columns).
    for position, name in enumerate(df.columns):
        series = df.iloc[:, position]

        if name in feature_names:
            role = "feature"
            status, note = check_feature_column(series)
        elif name == LABEL_COLUMN:
            role = "target"
            status, note = check_text_column(series)
        elif name == SOURCE_COLUMN:
            role = "metadata"
            status, note = check_text_column(series)
            # Extra sanity check: one distinct value per raw CSV file.
            n_files = series.nunique()
            if status == PASS and n_files != EXPECTED_SOURCE_FILES:
                status = WARN
                note = f"{n_files} distinct files, expected {EXPECTED_SOURCE_FILES}"
        else:
            role = "unexpected"
            status, note = WARN, "not part of the expected 80 columns"

        rows.append({"column": str(name), "role": role,
                     "dtype": str(series.dtype), "status": status, "note": note})

    # Columns we expected but did not find get their own FAIL rows.
    present = set(df.columns)
    for name in EXPECTED_COLUMNS:
        if name not in present:
            role = "target" if name == LABEL_COLUMN else (
                "metadata" if name == SOURCE_COLUMN else "feature")
            rows.append({"column": name, "role": role, "dtype": "-",
                         "status": FAIL, "note": "MISSING from DataFrame"})
    return rows


# --------------------------------------------------------------------------- #
# 4. Safety guard: prove we did not change the DataFrame's structure
# --------------------------------------------------------------------------- #
def _structure_snapshot(df: pd.DataFrame):
    """A cheap 'fingerprint' of the structure: shape, column names, dtypes."""
    return df.shape, tuple(df.columns), tuple(str(d) for d in df.dtypes)


# --------------------------------------------------------------------------- #
# 5. Report printing
# --------------------------------------------------------------------------- #
def print_validation_report(df: pd.DataFrame,
                            rows: List[Dict[str, str]],
                            issues: List[Tuple[str, str]]) -> None:
    """Print the column table, a dtype summary, warnings and the final verdict."""
    line = "=" * 92
    print("\n" + line)
    print("STAGE 2 - DATA TYPE VALIDATION REPORT")
    print(line)
    print(f"DataFrame shape: {df.shape[0]:,} rows x {df.shape[1]} columns "
          f"(expected {EXPECTED_TOTAL_COLUMNS} columns)\n")

    print(f"{'#':>3}  {'Column':<30} {'Role':<10} {'Dtype':<10} {'Status':<6} Note")
    print("-" * 92)
    for i, row in enumerate(rows, start=1):
        print(f"{i:>3}  {row['column']:<30} {row['role']:<10} "
              f"{row['dtype']:<10} {row['status']:<6} {row['note']}")

    print("\nDtype summary (how many columns of each dtype):")
    for dtype, count in df.dtypes.astype(str).value_counts().items():
        print(f"  {dtype:<12} {count}")

    problems = [(s, m) for s, m in issues] + [
        (r["status"], f"{r['column']}: {r['note']}")
        for r in rows if r["status"] != PASS
    ]
    print("\nWarnings and failures:")
    if problems:
        for status, message in problems:
            print(f"  [{status}] {message}")
    else:
        print("  None")

    n_fail = sum(1 for s, _ in problems if s == FAIL)
    n_warn = sum(1 for s, _ in problems if s == WARN)
    print("\n" + line)
    if n_fail:
        print(f"RESULT: VALIDATION FAILED  ({n_fail} failure(s), {n_warn} warning(s))")
    elif n_warn:
        print(f"RESULT: PASSED WITH WARNINGS  ({n_warn} warning(s))")
    else:
        print("RESULT: ALL CHECKS PASSED")
    print(line)


# --------------------------------------------------------------------------- #
# 6. The one function you call from the notebook
# --------------------------------------------------------------------------- #
def validate_data_types(df: pd.DataFrame,
                        raise_on_error: bool = True,
                        verbose: bool = True) -> pd.DataFrame:
    """Validate column presence and data types, then return the SAME DataFrame.

    Parameters
    ----------
    df             : the consolidated DataFrame from load_and_consolidate().
    raise_on_error : if True, raise ValueError when any check is FAIL, so a
                     bad dataset cannot silently flow into Stage 3.
    verbose        : if True, print the full report.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    before = _structure_snapshot(df)

    issues = check_column_presence(df)
    rows = build_column_rows(df)

    # Guard: validation must never alter shape, names or dtypes.
    if _structure_snapshot(df) != before:
        raise RuntimeError("Validator changed the DataFrame structure - this is a bug.")

    if verbose:
        print_validation_report(df, rows, issues)

    n_fail = sum(1 for s, _ in issues if s == FAIL) + sum(
        1 for r in rows if r["status"] == FAIL)
    if n_fail and raise_on_error:
        raise ValueError(
            f"Data type validation failed with {n_fail} failure(s). "
            "See the report above for details."
        )

    return df  # the very same object we received, untouched


if __name__ == "__main__":
    # Terminal test:  python -m preprocessing.data_validator
    from preprocessing.data_loader import load_and_consolidate

    validate_data_types(load_and_consolidate())