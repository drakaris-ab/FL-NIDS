"""
preprocessing/dataset_integrity_analyzer.py
===========================================
FL-NIDS | Phase 3 (Data Preprocessing) | Dataset Integrity and EDA Verification

Purpose
-------
Re-calculate, from scratch, eight earlier EDA findings about the consolidated
CIC-IDS2017 DataFrame and decide whether each one is VERIFIED, PARTIALLY
VERIFIED or NOT VERIFIED:

    Case 1  missing values              Case 5  feature-vector label conflicts
    Case 2  infinite values             Case 6  zero-variance features
    Case 3  exact duplicate records     Case 7  highly correlated feature groups
    Case 4  identical feature vectors   Case 8  target classes and imbalance

This module is an INVESTIGATION tool. It never drops, fills, replaces, scales,
encodes, renames, re-types or splits anything, and the DataFrame you pass in is
unchanged afterwards. Whenever a calculation needs "temporary" data (for
example, finite-only rows for correlation), it is created inside the
calculation and thrown away.

Core idea used for duplicates (Cases 3, 4, 5)
---------------------------------------------
Every row is given a small integer GROUP ID: two rows get the same id if and
only if they are equal in all the chosen columns (NaN equals NaN, exactly like
pandas' own `DataFrame.duplicated`). We build the ids one column at a time, so
only a couple of 22 MB arrays are alive at once, instead of 78 at once.
After that, everything (group sizes, labels per group, files per group) is
simple counting on integers, which is fast and light on memory.
"""

import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
LABEL_COLUMN = "Label"
SOURCE_COLUMN = "Source_File"
EXPECTED_ROWS = 2_830_743
EXPECTED_TOTAL_COLUMNS = 80
EXPECTED_FEATURE_COUNT = 78

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "dataset_integrity_analysis"

CORRELATION_THRESHOLD = 0.95        # |r| >= this counts as "highly correlated"
RARE_CLASS_PCT_THRESHOLD = 0.1      # a class below 0.1 % of rows is "very small"
EXTREME_IMBALANCE_RATIO = 100.0     # majority:minority >= 100:1 is called "extreme"
MAX_INDICES_PER_GROUP = 50          # row indices listed per group in group-level CSVs

SEP = " | "                         # separator inside list-like text cells
MISSING_TEXT = "<MISSING>"          # stand-in name for a missing label / file

STATUS_VERIFIED = "VERIFIED"
STATUS_PARTIAL = "PARTIALLY VERIFIED"
STATUS_NOT = "NOT VERIFIED"

# The eight earlier findings. Edit a number here if your notes differ.
PREVIOUS_FINDINGS = {
    1: {"name": "Missing values", "reported": 1_358,
        "text": "1,358 missing cells"},
    2: {"name": "Infinite values", "reported": 4_376, "reported_features": 2,
        "text": "4,376 infinite values across 2 features"},
    3: {"name": "Exact duplicate records", "reported": 308_381,
        "text": "308,381 exact duplicate records (all 79 columns incl. Label)"},
    4: {"name": "Identical feature vectors", "reported": 597_052,
        "text": "597,052 rows with identical feature vectors (78 features)"},
    5: {"name": "Feature-vector conflicts", "reported": 82_870,
        "text": "82,870 feature-vector conflicts (same features, different Label)"},
    6: {"name": "Zero-variance features", "reported": 8,
        "text": "8 zero-variance features"},
    7: {"name": "Highly correlated groups", "reported": 14,
        "text": "14 highly correlated feature groups (|r| >= 0.95)"},
    8: {"name": "Target classes and imbalance", "reported": 15,
        "text": "15 target classes with extreme class imbalance"},
}


# --------------------------------------------------------------------------- #
# 0. Generic helpers
# --------------------------------------------------------------------------- #
def _validate_input(df: pd.DataFrame) -> None:
    """Stop early, with a clear message, if the input cannot be analysed."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("The DataFrame is empty.")
    for required in (LABEL_COLUMN, SOURCE_COLUMN):
        if required not in df.columns:
            raise ValueError(f"Required column '{required}' not found. Pass the "
                             "DataFrame returned by load_and_consolidate().")
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {dupes}")


def _feature_columns(df: pd.DataFrame) -> List[str]:
    """The original feature columns = everything except Label and Source_File."""
    return [c for c in df.columns if c not in (LABEL_COLUMN, SOURCE_COLUMN)]


def _structure_fingerprint(df: pd.DataFrame):
    """Cheap proof that nothing changed: shape, names, dtypes and a hash of a sample."""
    sample_hash = int(pd.util.hash_pandas_object(df.iloc[::997], index=True).sum())
    return (df.shape, tuple(df.columns), tuple(str(d) for d in df.dtypes), sample_hash)


def _fmt(n) -> str:
    """Integer with thousands separators."""
    return f"{int(n):,}"


def _pct(part, whole) -> float:
    return float(part) / float(whole) * 100.0 if whole else 0.0


def _table_lines(table: pd.DataFrame, max_rows: Optional[int] = None) -> List[str]:
    """Turn a DataFrame into printable lines (optionally only the first rows)."""
    if table.empty:
        return ["  (none)"]
    shown = table if max_rows is None else table.head(max_rows)
    lines = shown.to_string(index=False, float_format=lambda x: f"{x:.4f}").split("\n")
    if max_rows is not None and len(table) > max_rows:
        lines.append(f"  ... {len(table) - max_rows:,} more row(s) (complete list is in the CSV file)")
    return lines


def _float_values(series: pd.Series) -> np.ndarray:
    """Return a column as a READ-ONLY float64 array (a view, no copy, for float64)."""
    if isinstance(series.dtype, np.dtype):
        values = series.to_numpy(dtype="float64")
    else:                                   # nullable extension dtypes
        values = series.to_numpy(dtype="float64", na_value=np.nan)
    values.flags.writeable = False          # makes accidental writes impossible
    return values


def _factorize_with_names(series: pd.Series) -> Tuple[np.ndarray, List[str]]:
    """Turn a column into integer codes. Code 0 = missing; 1..k = distinct values.

    Returns (codes, names) where names[code] is the text of that value.
    """
    codes, uniques = pd.factorize(series)           # missing -> -1
    codes = codes.astype(np.int64) + 1              # missing -> 0
    names = [MISSING_TEXT] + [str(u) for u in uniques]
    return codes, names


def _compare_counts(reported: int, primary_name: str, primary_value: int,
                    alternatives: Dict[str, int]) -> Tuple[str, str]:
    """Compare a reported number with the recalculated one.

    VERIFIED            -> equals the primary (natural) definition
    PARTIALLY VERIFIED  -> equals a DIFFERENT counting definition
    NOT VERIFIED        -> equals none of them
    """
    if reported == primary_value:
        return STATUS_VERIFIED, (f"Reported {reported:,} equals the recalculated "
                                 f"'{primary_name}' ({primary_value:,}).")
    for name, value in alternatives.items():
        if reported == value:
            return STATUS_PARTIAL, (
                f"Reported {reported:,} equals '{name}' ({value:,}), not "
                f"'{primary_name}' ({primary_value:,}). It is correct only under "
                "that different counting definition.")
    others = "; ".join(f"{n} = {v:,}" for n, v in alternatives.items())
    return STATUS_NOT, (f"Reported {reported:,} does not equal '{primary_name}' "
                        f"({primary_value:,})" + (f" or any alternative definition ({others})." if others else "."))


def _verification(case: int, actual_text: str, status: str, explanation: str) -> dict:
    info = PREVIOUS_FINDINGS[case]
    return {
        "Case": f"Case {case}: {info['name']}",
        "Previously Reported Finding": info["text"],
        "Actual Finding": actual_text,
        "Verification Status": status,
        "Explanation": explanation,
    }


# --------------------------------------------------------------------------- #
# 1. Shared, cached building blocks (computed once, reused by several cases)
# --------------------------------------------------------------------------- #
def _source_info(df: pd.DataFrame, shared: dict):
    """Integer code (0..7) of the source file of every row, plus the file names."""
    if "source" not in shared:
        codes, uniques = pd.factorize(df[SOURCE_COLUMN])
        if (codes < 0).any():
            raise ValueError(f"'{SOURCE_COLUMN}' contains missing values.")
        shared["source"] = (codes.astype(np.int64), [str(u) for u in uniques])
    return shared["source"]


def _label_info(df: pd.DataFrame, shared: dict):
    """Integer code of the Label of every row (0 = missing) and the label names."""
    if "label" not in shared:
        shared["label"] = _factorize_with_names(df[LABEL_COLUMN])
    return shared["label"]


def _refine_ids(ids: np.ndarray, codes: np.ndarray, n_codes: int) -> np.ndarray:
    """Split existing groups by one more column.

    ids*n_codes + codes is unique for every (old group, new value) pair. The
    product stays below ~8e12 (rows * rows), far inside the int64 range.
    pd.factorize then renumbers the combined values as dense ids 0..G-1.
    """
    combined = ids.astype(np.int64) * n_codes + codes
    new_ids, _ = pd.factorize(combined)
    return new_ids.astype(np.int64)


def compute_row_group_ids(df: pd.DataFrame, columns: List[str]) -> np.ndarray:
    """Give every row a group id: same id <=> equal in ALL the given columns."""
    ids = np.zeros(len(df), dtype=np.int64)
    for name in columns:                            # one column at a time = low memory
        codes, uniques = pd.factorize(df[name])
        codes = codes.astype(np.int64) + 1          # NaN -> 0, so NaN == NaN
        ids = _refine_ids(ids, codes, len(uniques) + 1)
    return ids


@dataclass
class GroupIndex:
    """Everything we need to know about the groups, in integer arrays.

    ids    : group id of every row (length = number of rows)
    counts : number of rows in every group
    order  : row positions sorted by group (original order kept inside a group)
    starts : where each group's block begins inside `order`
    """
    ids: np.ndarray
    counts: np.ndarray
    order: np.ndarray
    starts: np.ndarray

    @property
    def n_groups(self) -> int:
        return len(self.counts)

    def members(self, group: int, limit: Optional[int] = None) -> np.ndarray:
        """Row positions of one group (first `limit` of them if limit is given)."""
        start, size = int(self.starts[group]), int(self.counts[group])
        take = size if limit is None else min(size, limit)
        return self.order[start:start + take]

    def first_positions(self) -> np.ndarray:
        """Row position of the first occurrence of every group."""
        return self.order[self.starts]


def build_group_index(ids: np.ndarray) -> GroupIndex:
    counts = np.bincount(ids)
    order = np.argsort(ids, kind="stable")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    return GroupIndex(ids=ids, counts=counts, order=order, starts=starts)


def _feature_groups(df: pd.DataFrame, shared: dict) -> GroupIndex:
    """Groups of rows with identical values in all feature columns."""
    if "feature_groups" not in shared:
        ids = compute_row_group_ids(df, _feature_columns(df))
        shared["feature_groups"] = build_group_index(ids)
    return shared["feature_groups"]


def _record_groups(df: pd.DataFrame, shared: dict) -> GroupIndex:
    """Groups of rows identical in all features AND Label (Source_File excluded)."""
    if "record_groups" not in shared:
        fg = _feature_groups(df, shared)
        label_codes, label_names = _label_info(df, shared)
        ids = _refine_ids(fg.ids, label_codes, len(label_names))
        shared["record_groups"] = build_group_index(ids)
    return shared["record_groups"]


def _missing_row_mask(df: pd.DataFrame, shared: dict) -> np.ndarray:
    """True for every row that has at least one missing cell (any column)."""
    if "missing_row_mask" not in shared:
        mask = np.zeros(len(df), dtype=bool)
        for position in range(df.shape[1]):
            mask |= df.iloc[:, position].isna().to_numpy()   # |= changes OUR array only
        shared["missing_row_mask"] = mask
    return shared["missing_row_mask"]


def _distinct_values_per_group(group_ids: np.ndarray, value_codes: np.ndarray,
                               value_names: List[str], n_values: int):
    """For each group, list which distinct values (labels / files) occur, and how often.

    group_ids and value_codes are aligned, one entry per row. Returns
    (table, pair_group, pair_value, pair_count) where `table` is indexed by group id
    with columns n_distinct, values, values_with_counts.
    """
    combined = group_ids.astype(np.int64) * n_values + value_codes
    pairs, pair_count = np.unique(combined, return_counts=True)   # distinct (group, value)
    pair_group = pairs // n_values
    pair_value = (pairs % n_values).astype(np.int64)
    names = np.asarray(value_names, dtype=object)[pair_value]
    text = pd.DataFrame({"group_id": pair_group, "name": names, "count": pair_count})
    text["name_count"] = text["name"] + ":" + text["count"].astype(str)
    table = text.groupby("group_id", sort=True).agg(
        n_distinct=("name", "size"),
        values=("name", SEP.join),
        values_with_counts=("name_count", SEP.join),
    )
    return table, pair_group, pair_value, pair_count


def _row_identity(df: pd.DataFrame, positions: np.ndarray) -> Dict[str, np.ndarray]:
    """df index, Source_File and Label for the given row positions."""
    return {
        "df_index": df.index[positions].to_numpy(),
        "row_position": positions,
        "Source_File": df[SOURCE_COLUMN].iloc[positions].astype(object).to_numpy(),
        "Label": df[LABEL_COLUMN].iloc[positions].astype(object).to_numpy(),
    }


def _cells_to_row_table(df: pd.DataFrame, cells: pd.DataFrame,
                        count_name: str, list_name: str) -> pd.DataFrame:
    """Collapse a one-line-per-cell table into one line per affected row."""
    columns = ["df_index", "row_position", "Source_File", "Label", count_name, list_name]
    if cells.empty:
        return pd.DataFrame(columns=columns)
    grouped = cells.groupby("row_position", sort=True).agg(
        **{count_name: ("column", "size"), list_name: ("cell_text", SEP.join)})
    positions = grouped.index.to_numpy()
    table = pd.DataFrame({**_row_identity(df, positions),
                          count_name: grouped[count_name].to_numpy(),
                          list_name: grouped[list_name].to_numpy()})
    return table[columns]


def _records_frame(df: pd.DataFrame, positions: np.ndarray,
                   group_ids: np.ndarray, group_sizes: np.ndarray) -> pd.DataFrame:
    """Full records (identity + group info + all columns) for the given row positions."""
    front = pd.DataFrame({"df_index": df.index[positions].to_numpy(),
                          "row_position": positions,
                          "group_id": group_ids,
                          "group_size": group_sizes})
    body = df.iloc[positions][[SOURCE_COLUMN, LABEL_COLUMN] + _feature_columns(df)]
    return pd.concat([front, body.reset_index(drop=True)], axis=1)


def _example_positions(gi: GroupIndex, group_mask: np.ndarray, max_groups: int,
                       max_rows_per_group: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pick the largest groups (where group_mask is True) and a few rows of each."""
    candidates = np.flatnonzero(group_mask)
    if len(candidates) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    largest = candidates[np.argsort(-gi.counts[candidates], kind="stable")[:max_groups]]
    pos_parts = [gi.members(int(g), max_rows_per_group) for g in largest]
    gid_parts = [np.full(len(p), g, dtype=np.int64) for p, g in zip(pos_parts, largest)]
    return np.concatenate(pos_parts), np.concatenate(gid_parts)


def _all_group_member_positions(gi: GroupIndex, group_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Row positions of EVERY row in groups where group_mask is True (sorted by group)."""
    sorted_ids = gi.ids[gi.order]
    keep = group_mask[sorted_ids]
    return gi.order[keep], sorted_ids[keep]


# --------------------------------------------------------------------------- #
# CASE 1: Missing values
# --------------------------------------------------------------------------- #
def analyze_case1_missing_values(df: pd.DataFrame, shared: Optional[dict] = None) -> dict:
    """Recalculate and verify the reported 1,358 missing cells.

    Inputs : the consolidated DataFrame (read-only).
    Output : dict with 'metrics', 'reports' (CSV tables), 'console' (text lines)
             and 'verification' (one row of the final summary table).
    """
    shared = {} if shared is None else shared
    source_codes, source_names = _source_info(df, shared)
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols

    # --- per-column counts (one column at a time = small temporary memory) ---
    records, cell_positions, cell_columns = [], [], []
    for position, name in enumerate(df.columns):
        mask = df.iloc[:, position].isna().to_numpy()
        count = int(np.count_nonzero(mask))
        records.append({"column": name, "dtype": str(df.dtypes.iloc[position]),
                        "missing_count": count,
                        "missing_pct_of_rows": _pct(count, n_rows)})
        if count:
            found = np.flatnonzero(mask)
            cell_positions.append(found)
            cell_columns.append(np.full(len(found), name, dtype=object))
    by_column = pd.DataFrame(records).sort_values(
        ["missing_count", "column"], ascending=[False, True]).reset_index(drop=True)

    if cell_positions:
        cells = pd.DataFrame({"row_position": np.concatenate(cell_positions),
                              "column": np.concatenate(cell_columns)})
    else:
        cells = pd.DataFrame({"row_position": np.array([], dtype=np.int64),
                              "column": np.array([], dtype=object)})
    cells["cell_text"] = cells["column"]

    missing_cells = len(cells)
    affected_rows = _cells_to_row_table(df, cells, "n_missing_in_row", "missing_columns")
    rows_with_missing = len(affected_rows)

    # --- per Source_File ---
    n_files = len(source_names)
    rows_per_file = np.bincount(source_codes, minlength=n_files)
    cells_per_file = np.bincount(source_codes[cells["row_position"].to_numpy()], minlength=n_files)
    rows_hit_per_file = np.bincount(
        source_codes[affected_rows["row_position"].to_numpy().astype(np.int64)], minlength=n_files)
    by_source = pd.DataFrame({
        "Source_File": source_names,
        "rows": rows_per_file,
        "total_cells": rows_per_file * n_cols,
        "missing_cells": cells_per_file,
        "missing_pct_of_cells": cells_per_file / (rows_per_file * n_cols) * 100,
        "rows_with_missing": rows_hit_per_file,
        "pct_of_all_missing_cells": cells_per_file / missing_cells * 100 if missing_cells else 0.0,
    }).sort_values(["missing_cells", "Source_File"], ascending=[False, True]).reset_index(drop=True)

    # --- do missing values occur together in the same row? ---
    multi_rows = int((affected_rows["n_missing_in_row"] > 1).sum()) if rows_with_missing else 0
    per_row_dist = (affected_rows["n_missing_in_row"].value_counts().sort_index()
                    .rename_axis("missing_cells_in_row").reset_index(name="rows")
                    if rows_with_missing else pd.DataFrame(columns=["missing_cells_in_row", "rows"]))
    combos = (affected_rows["missing_columns"].value_counts().rename_axis("missing_columns_combination")
              .reset_index(name="rows") if rows_with_missing else
              pd.DataFrame(columns=["missing_columns_combination", "rows"]))

    # --- verification ---
    row_mask = np.zeros(n_rows, dtype=bool)             # reused by Case 2 (overlap with infinity)
    row_mask[cells["row_position"].to_numpy()] = True
    shared["missing_row_mask"] = row_mask
    reported = PREVIOUS_FINDINGS[1]["reported"]
    status, why = _compare_counts(reported, "missing cells", missing_cells,
                                  {"rows containing missing values": rows_with_missing})
    top_col = by_column.iloc[0] if missing_cells else None
    top_src = by_source.iloc[0] if missing_cells else None
    meaning = ("Every missing cell is a NaN produced when a CSV field was empty or unreadable. ")
    verification = _verification(
        1, f"{missing_cells:,} missing cells in {rows_with_missing:,} rows across "
           f"{int((by_column['missing_count'] > 0).sum())} column(s)", status, meaning + why)

    console = [
        "CASE 1 - MISSING VALUES", "-" * 60,
        f"Total cells            : {_fmt(total_cells)}",
        f"Missing cells          : {_fmt(missing_cells)}  ({_pct(missing_cells, total_cells):.6f}% of all cells)",
        f"Rows with >= 1 missing : {_fmt(rows_with_missing)}  ({_pct(rows_with_missing, n_rows):.6f}% of rows)",
        f"Rows with 2+ missing columns (missing together): {_fmt(multi_rows)}",
        "", "Columns containing missing values:",
        *_table_lines(by_column[by_column["missing_count"] > 0]),
        "", "Missing values per Source_File:", *_table_lines(by_source),
        "", "How many cells are missing in each affected row:", *_table_lines(per_row_dist),
        "", "Most common missing-column combinations:", *_table_lines(combos, 10),
        "", "Sample affected rows (with Source_File and Label):", *_table_lines(affected_rows, 10),
    ]
    if top_col is not None:
        console += ["", f"Most affected column     : {top_col['column']} ({_fmt(top_col['missing_count'])})",
                    f"Most affected source file: {top_src['Source_File']} ({_fmt(top_src['missing_cells'])})"]
    console += ["", f"Verification: {status} - {why}"]

    return {
        "metrics": {"total_cells": total_cells, "missing_cells": missing_cells,
                    "rows_with_missing": rows_with_missing, "rows_with_multiple_missing": multi_rows},
        "reports": {"missing_values_by_column.csv": by_column,
                    "missing_values_affected_rows.csv": affected_rows,
                    "missing_values_by_source_file.csv": by_source},
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 2: Infinite values
# --------------------------------------------------------------------------- #
def analyze_case2_infinite_values(df: pd.DataFrame, shared: Optional[dict] = None) -> dict:
    """Recalculate and verify the reported 4,376 infinite values in two features."""
    shared = {} if shared is None else shared
    source_codes, source_names = _source_info(df, shared)
    n_rows, n_cols = df.shape

    records, parts_pos, parts_col, parts_sign = [], [], [], []
    for position, name in enumerate(df.columns):
        series = df.iloc[:, position]
        is_float = ptypes.is_float_dtype(series.dtype)
        pos_inf = neg_inf = 0
        if is_float:                                     # only float columns can hold inf
            values = _float_values(series)
            pos_mask, neg_mask = values == np.inf, values == -np.inf
            pos_inf, neg_inf = int(np.count_nonzero(pos_mask)), int(np.count_nonzero(neg_mask))
            if pos_inf or neg_inf:
                found = np.flatnonzero(pos_mask | neg_mask)
                parts_pos.append(found)
                parts_col.append(np.full(len(found), name, dtype=object))
                parts_sign.append(np.where(values[found] > 0, "inf", "-inf").astype(object))
        records.append({"column": name, "dtype": str(series.dtype), "can_hold_inf": is_float,
                        "pos_inf_count": pos_inf, "neg_inf_count": neg_inf,
                        "total_inf_count": pos_inf + neg_inf,
                        "inf_pct_of_rows": _pct(pos_inf + neg_inf, n_rows)})
    by_column = pd.DataFrame(records).sort_values(
        ["total_inf_count", "column"], ascending=[False, True]).reset_index(drop=True)

    if parts_pos:
        cells = pd.DataFrame({"row_position": np.concatenate(parts_pos),
                              "column": np.concatenate(parts_col),
                              "sign": np.concatenate(parts_sign)})
    else:
        cells = pd.DataFrame({"row_position": np.array([], dtype=np.int64),
                              "column": np.array([], dtype=object),
                              "sign": np.array([], dtype=object)})
    cells["cell_text"] = cells["column"] + "=" + cells["sign"]

    total_inf = len(cells)
    pos_total = int((cells["sign"] == "inf").sum())
    neg_total = total_inf - pos_total
    affected_rows = _cells_to_row_table(df, cells, "n_inf_cells_in_row", "inf_cells")
    rows_with_inf = len(affected_rows)
    columns_with_inf = by_column.loc[by_column["total_inf_count"] > 0, "column"].tolist()

    # --- overlap with missing values (same row) ---
    missing_mask = _missing_row_mask(df, shared)
    inf_positions = affected_rows["row_position"].to_numpy().astype(np.int64)
    inf_and_missing = int(np.count_nonzero(missing_mask[inf_positions])) if rows_with_inf else 0
    if rows_with_inf:
        affected_rows["row_also_has_missing"] = missing_mask[inf_positions]
    else:
        affected_rows["row_also_has_missing"] = pd.Series(dtype=bool)
    rows_with_missing = int(np.count_nonzero(missing_mask))

    # --- per Source_File ---
    n_files = len(source_names)
    cell_src = source_codes[cells["row_position"].to_numpy()]
    pos_src = cell_src[(cells["sign"] == "inf").to_numpy()]
    neg_src = cell_src[(cells["sign"] == "-inf").to_numpy()]
    rows_per_file = np.bincount(source_codes, minlength=n_files)
    rows_hit = np.bincount(source_codes[inf_positions], minlength=n_files)
    also_missing = affected_rows["row_also_has_missing"].to_numpy().astype(bool)
    both_hit = np.bincount(source_codes[inf_positions[also_missing]], minlength=n_files)
    by_source = pd.DataFrame({
        "Source_File": source_names, "rows": rows_per_file,
        "pos_inf_cells": np.bincount(pos_src, minlength=n_files),
        "neg_inf_cells": np.bincount(neg_src, minlength=n_files),
        "total_inf_cells": np.bincount(cell_src, minlength=n_files),
        "rows_with_inf": rows_hit,
        "rows_with_inf_and_missing": both_hit,
        "pct_of_all_inf_cells": np.bincount(cell_src, minlength=n_files) / total_inf * 100 if total_inf else 0.0,
    }).sort_values(["total_inf_cells", "Source_File"], ascending=[False, True]).reset_index(drop=True)

    # --- verification ---
    reported = PREVIOUS_FINDINGS[2]["reported"]
    reported_features = PREVIOUS_FINDINGS[2]["reported_features"]
    n_feat = len(columns_with_inf)
    status, why = _compare_counts(reported, "infinite cells (+inf and -inf)", total_inf,
                                  {"rows containing infinity": rows_with_inf})
    if status == STATUS_VERIFIED and n_feat != reported_features:
        status = STATUS_PARTIAL
        why += (f" However, the report said {reported_features} affected features, "
                f"but {n_feat} column(s) contain infinity: {columns_with_inf}.")
    elif status == STATUS_VERIFIED:
        why += f" The claim of {reported_features} affected features is also correct: {columns_with_inf}."
    verification = _verification(
        2, f"{total_inf:,} infinite cells (+inf {pos_total:,}, -inf {neg_total:,}) in {n_feat} "
           f"column(s) and {rows_with_inf:,} row(s)", status,
        "Infinity usually appears when a rate (amount / time) is computed with a zero duration. " + why)

    console = [
        "CASE 2 - INFINITE VALUES", "-" * 60,
        f"Total infinite cells : {_fmt(total_inf)}  (+inf: {_fmt(pos_total)}, -inf: {_fmt(neg_total)})",
        f"Columns with infinity: {n_feat} -> {columns_with_inf}",
        f"Rows with infinity   : {_fmt(rows_with_inf)}",
        f"Rows with BOTH missing and infinity: {_fmt(inf_and_missing)}  "
        f"(rows with missing in total: {_fmt(rows_with_missing)})",
        "", "Infinite values per column (only columns with infinity):",
        *_table_lines(by_column[by_column["total_inf_count"] > 0]),
        "", "Infinite values per Source_File:", *_table_lines(by_source),
        "", "Sample affected rows with exact values:", *_table_lines(affected_rows, 10),
        "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"total_infinite_cells": total_inf, "pos_inf": pos_total, "neg_inf": neg_total,
                    "columns_with_inf": columns_with_inf, "rows_with_inf": rows_with_inf,
                    "rows_with_inf_and_missing": inf_and_missing},
        "reports": {"infinite_values_by_column.csv": by_column,
                    "infinite_values_affected_rows.csv": affected_rows,
                    "infinite_values_by_source_file.csv": by_source},
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 3: Exact duplicate records (all 79 original columns, Source_File excluded)
# --------------------------------------------------------------------------- #
def analyze_case3_exact_duplicates(df: pd.DataFrame, shared: Optional[dict] = None,
                                   export_full_records: bool = False,
                                   max_example_groups: int = 20,
                                   max_rows_per_example_group: int = 5) -> dict:
    """Recalculate and verify the reported 308,381 exact duplicate records.

    Two rows are exact duplicates when ALL 78 features AND Label are equal.
    Source_File is metadata and is NOT compared.
    """
    shared = {} if shared is None else shared
    source_codes, source_names = _source_info(df, shared)
    label_codes, label_names = _label_info(df, shared)
    gi = _record_groups(df, shared)
    ids, counts = gi.ids, gi.counts
    n_rows, n_src = len(df), len(source_names)

    in_dup_group = counts[ids] > 1                      # row belongs to a duplicate group
    dup_positions = np.flatnonzero(in_dup_group)
    dup_group_mask = counts > 1
    dup_group_ids = np.flatnonzero(dup_group_mask)
    n_dup_groups = len(dup_group_ids)
    rows_in_dup_groups = int(counts[dup_group_mask].sum())
    extras = n_rows - gi.n_groups                       # rows beyond the first occurrence
    extra_mask = pd.Series(ids).duplicated().to_numpy() # same meaning as df.duplicated(keep="first")
    if int(extra_mask.sum()) != extras or rows_in_dup_groups - n_dup_groups != extras:
        raise RuntimeError("Internal duplicate-count cross-check failed (bug).")
    max_group = int(counts.max())

    # --- group summary (one line per duplicate group) ---
    src_table, *_ = _distinct_values_per_group(ids[dup_positions], source_codes[dup_positions],
                                               source_names, n_src)
    src_table = src_table.reindex(dup_group_ids)
    first_pos = gi.order[gi.starts[dup_group_ids]]
    group_summary = pd.DataFrame({
        "group_id": dup_group_ids,
        "group_size": counts[dup_group_ids],
        "Label": df[LABEL_COLUMN].iloc[first_pos].astype(object).to_numpy(),
        "n_source_files": src_table["n_distinct"].to_numpy(),
        "spans_multiple_files": (src_table["n_distinct"] > 1).to_numpy(),
        "source_files": src_table["values"].to_numpy(),
        "source_file_counts": src_table["values_with_counts"].to_numpy(),
        "first_df_index": df.index[first_pos].to_numpy(),
        "first_row_position": first_pos,
    }).sort_values(["group_size", "group_id"], ascending=[False, True]).reset_index(drop=True)

    multi_file_groups = int(group_summary["spans_multiple_files"].sum())
    rows_in_multi_file = int(group_summary.loc[group_summary["spans_multiple_files"], "group_size"].sum())

    # --- group-size distribution ---
    edges = pd.cut(group_summary["group_size"], bins=[1, 2, 3, 4, 5, 10, 100, 1000, np.inf],
                   labels=["2", "3", "4", "5", "6-10", "11-100", "101-1000", ">1000"])
    size_dist = (edges.value_counts().reindex(["2", "3", "4", "5", "6-10", "11-100", "101-1000", ">1000"])
                 .rename_axis("group_size_range").reset_index(name="groups"))

    # --- per Source_File (extras are attributed to the file of the repeated occurrence) ---
    extra_positions = np.flatnonzero(extra_mask)
    first_src_of_group = source_codes[gi.first_positions()]
    extra_src = source_codes[extra_positions]
    cross_file = extra_src != first_src_of_group[ids[extra_positions]]
    rows_per_file = np.bincount(source_codes, minlength=n_src)
    by_source = pd.DataFrame({
        "Source_File": source_names,
        "rows": rows_per_file,
        "rows_in_duplicate_groups": np.bincount(source_codes[dup_positions], minlength=n_src),
        "duplicate_rows_beyond_first": np.bincount(extra_src, minlength=n_src),
        "extras_first_seen_in_same_file": np.bincount(extra_src[~cross_file], minlength=n_src),
        "extras_first_seen_in_other_file": np.bincount(extra_src[cross_file], minlength=n_src),
    })
    by_source["pct_rows_in_duplicate_groups"] = by_source["rows_in_duplicate_groups"] / by_source["rows"] * 100
    by_source["pct_rows_that_are_extras"] = by_source["duplicate_rows_beyond_first"] / by_source["rows"] * 100
    by_source = by_source.sort_values("duplicate_rows_beyond_first", ascending=False).reset_index(drop=True)

    # --- per Label ---
    n_lab = len(label_names)
    lab_total = np.bincount(label_codes, minlength=n_lab)
    lab_in_dup = np.bincount(label_codes[dup_positions], minlength=n_lab)
    lab_extra = np.bincount(label_codes[extra_positions], minlength=n_lab)
    by_label = pd.DataFrame({"Label": label_names, "rows": lab_total,
                             "rows_in_duplicate_groups": lab_in_dup,
                             "duplicate_rows_beyond_first": lab_extra})
    by_label = by_label[by_label["rows"] > 0].copy()
    by_label["pct_of_label_rows_that_are_extras"] = by_label["duplicate_rows_beyond_first"] / by_label["rows"] * 100
    by_label = by_label.sort_values("duplicate_rows_beyond_first", ascending=False).reset_index(drop=True)

    # --- representative records (examples) or every record (full mode) ---
    reports = {"exact_duplicate_group_summary.csv": group_summary,
               "exact_duplicate_by_source_file.csv": by_source,
               "exact_duplicate_by_label.csv": by_label}
    full_exports, scope_note = [], ""
    ex_pos, ex_gid = _example_positions(gi, dup_group_mask, max_example_groups, max_rows_per_example_group)
    example_records = _records_frame(df, ex_pos, ex_gid, counts[ex_gid]) if len(ex_pos) else pd.DataFrame()
    if export_full_records:
        all_pos, all_gid = _all_group_member_positions(gi, dup_group_mask)
        full_exports.append({"filename": "exact_duplicate_records.csv", "positions": all_pos,
                             "group_ids": all_gid, "group_sizes": counts[all_gid]})
        scope_note = f"exact_duplicate_records.csv will contain ALL {len(all_pos):,} rows of duplicate groups."
    else:
        reports["exact_duplicate_records.csv"] = example_records
        scope_note = (f"exact_duplicate_records.csv holds EXAMPLES ONLY ({len(ex_pos):,} rows from the "
                      f"{min(max_example_groups, n_dup_groups):,} largest of {n_dup_groups:,} groups, up to "
                      f"{max_rows_per_example_group} rows each). Use export_full_records=True for all "
                      f"{rows_in_dup_groups:,} rows. The group summary CSV lists EVERY group.")

    # --- verification ---
    reported = PREVIOUS_FINDINGS[3]["reported"]
    status, why = _compare_counts(
        reported, "duplicate rows beyond the first occurrence", extras,
        {"rows belonging to duplicate groups": rows_in_dup_groups,
         "unique duplicate groups": n_dup_groups})
    verification = _verification(
        3, f"{extras:,} duplicate rows beyond first occurrence; {rows_in_dup_groups:,} rows in "
           f"{n_dup_groups:,} duplicate groups", status,
        "Pandas' df.duplicated() counts rows beyond the first occurrence. " + why)

    console = [
        "CASE 3 - EXACT DUPLICATE RECORDS (78 features + Label; Source_File excluded)", "-" * 60,
        f"Duplicate rows beyond first occurrence : {_fmt(extras)}   <- same meaning as df.duplicated().sum()",
        f"Rows belonging to duplicate groups     : {_fmt(rows_in_dup_groups)}   (first copies + extras)",
        f"Unique duplicate groups                : {_fmt(n_dup_groups)}",
        f"Largest duplicate group                : {_fmt(max_group)} identical rows",
        "",
        "Definitions:  group of 3 identical rows -> 1 group, 3 rows in the group, 2 rows beyond the first.",
        "",
        f"Groups whose copies span MORE than one CSV file: {_fmt(multi_file_groups)} "
        f"({_fmt(rows_in_multi_file)} rows); groups inside a single CSV: {_fmt(n_dup_groups - multi_file_groups)}",
        "", "Duplicate group sizes:", *_table_lines(size_dist),
        "", "Duplicates per Source_File:", *_table_lines(by_source),
        "", "Duplicates per Label:", *_table_lines(by_label),
        "", "Largest duplicate groups:", *_table_lines(group_summary[
            ["group_id", "group_size", "Label", "n_source_files", "first_df_index"]], 10),
        "", "Representative duplicate records (identity columns only):",
        *_table_lines(example_records[["df_index", "group_id", "group_size", SOURCE_COLUMN, LABEL_COLUMN]]
                      if len(example_records) else example_records, 12),
        "", scope_note, "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"duplicate_rows_beyond_first": extras, "rows_in_duplicate_groups": rows_in_dup_groups,
                    "unique_duplicate_groups": n_dup_groups, "largest_group": max_group,
                    "groups_spanning_multiple_files": multi_file_groups},
        "reports": reports, "full_record_exports": full_exports,
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 4: Identical feature vectors (78 features; Label and Source_File excluded)
# --------------------------------------------------------------------------- #
def _repeated_group_label_info(df: pd.DataFrame, shared: dict):
    """Labels and source files of every row that belongs to a repeated feature vector (cached)."""
    if "repeated_info" not in shared:
        gi = _feature_groups(df, shared)
        label_codes, label_names = _label_info(df, shared)
        source_codes, source_names = _source_info(df, shared)
        rep_positions = np.flatnonzero(gi.counts[gi.ids] > 1)
        rep_ids = gi.ids[rep_positions]
        label_table, pg, pv, pc = _distinct_values_per_group(
            rep_ids, label_codes[rep_positions], label_names, len(label_names))
        source_table, *_ = _distinct_values_per_group(
            rep_ids, source_codes[rep_positions], source_names, len(source_names))
        shared["repeated_info"] = {"positions": rep_positions, "label_table": label_table,
                                   "source_table": source_table,
                                   "pair_group": pg, "pair_label": pv}
    return shared["repeated_info"]


def analyze_case4_repeated_feature_vectors(df: pd.DataFrame, shared: Optional[dict] = None,
                                           export_full_records: bool = False,
                                           max_example_groups: int = 20,
                                           max_rows_per_example_group: int = 5) -> dict:
    """Recalculate and verify the reported 597,052 rows with identical feature vectors."""
    shared = {} if shared is None else shared
    label_codes, label_names = _label_info(df, shared)
    gi = _feature_groups(df, shared)
    info = _repeated_group_label_info(df, shared)
    counts, ids = gi.counts, gi.ids
    n_rows = len(df)

    rep_group_mask = counts > 1
    rep_group_ids = np.flatnonzero(rep_group_mask)
    n_rep_groups = len(rep_group_ids)
    rows_in_rep = int(counts[rep_group_mask].sum())
    extras = n_rows - gi.n_groups
    label_table, source_table = info["label_table"], info["source_table"]

    lab = label_table.reindex(rep_group_ids)
    src = source_table.reindex(rep_group_ids)
    single_mask = (lab["n_distinct"] == 1).to_numpy()
    n_single, n_multi = int(single_mask.sum()), int((~single_mask).sum())
    rows_single = int(counts[rep_group_ids][single_mask].sum())
    rows_multi = int(counts[rep_group_ids][~single_mask].sum())

    first_pos = gi.order[gi.starts[rep_group_ids]]
    group_summary = pd.DataFrame({
        "group_id": rep_group_ids,
        "group_size": counts[rep_group_ids],
        "n_unique_labels": lab["n_distinct"].to_numpy(),
        "labels": lab["values"].to_numpy(),
        "label_counts": lab["values_with_counts"].to_numpy(),
        "n_source_files": src["n_distinct"].to_numpy(),
        "source_files": src["values"].to_numpy(),
        "first_df_index": df.index[first_pos].to_numpy(),
        "first_row_position": first_pos,
    }).sort_values(["group_size", "group_id"], ascending=[False, True]).reset_index(drop=True)

    # --- label-wise statistics ---
    n_lab = len(label_names)
    rep_positions = info["positions"]
    extra_positions = np.flatnonzero(pd.Series(ids).duplicated().to_numpy())
    pair_group, pair_label = info["pair_group"], info["pair_label"]
    # pair_group holds ids of repeated groups; map each pair to "is this group single-label?"
    labels_per_group = np.zeros(gi.n_groups, dtype=np.int64)
    labels_per_group[label_table.index.to_numpy()] = label_table["n_distinct"].to_numpy()
    pair_single = labels_per_group[pair_group] == 1
    label_stats = pd.DataFrame({
        "Label": label_names,
        "rows": np.bincount(label_codes, minlength=n_lab),
        "rows_in_repeated_groups": np.bincount(label_codes[rep_positions], minlength=n_lab),
        "repeated_rows_beyond_first": np.bincount(label_codes[extra_positions], minlength=n_lab),
        "repeated_groups_involving_label": np.bincount(pair_label, minlength=n_lab),
        "groups_where_label_is_the_only_label": np.bincount(pair_label[pair_single], minlength=n_lab),
        "groups_shared_with_other_labels": np.bincount(pair_label[~pair_single], minlength=n_lab),
    })
    label_stats = label_stats[label_stats["rows"] > 0].copy()
    label_stats["pct_of_label_rows_in_repeated_groups"] = label_stats["rows_in_repeated_groups"] / label_stats["rows"] * 100
    label_stats = label_stats.sort_values("rows_in_repeated_groups", ascending=False).reset_index(drop=True)

    # --- examples / full records ---
    reports = {"repeated_feature_vector_summary.csv": group_summary,
               "repeated_feature_vector_label_stats.csv": label_stats}
    ex_pos, ex_gid = _example_positions(gi, rep_group_mask, max_example_groups, max_rows_per_example_group)
    examples = _records_frame(df, ex_pos, ex_gid, counts[ex_gid]) if len(ex_pos) else pd.DataFrame()
    reports["repeated_feature_vector_examples.csv"] = examples
    full_exports = []
    if export_full_records:
        all_pos, all_gid = _all_group_member_positions(gi, rep_group_mask)
        full_exports.append({"filename": "repeated_feature_vector_records.csv", "positions": all_pos,
                             "group_ids": all_gid, "group_sizes": counts[all_gid]})
        scope_note = f"repeated_feature_vector_records.csv will contain ALL {len(all_pos):,} repeated rows."
    else:
        scope_note = (f"repeated_feature_vector_examples.csv holds EXAMPLES ONLY ({len(ex_pos):,} rows of the "
                      f"largest {min(max_example_groups, n_rep_groups):,} groups). The summary CSV lists EVERY "
                      f"one of the {n_rep_groups:,} repeated groups; use export_full_records=True for all "
                      f"{rows_in_rep:,} rows.")

    # --- verification ---
    reported = PREVIOUS_FINDINGS[4]["reported"]
    status, why = _compare_counts(
        reported, "rows belonging to repeated feature-vector groups", rows_in_rep,
        {"repeated rows beyond the first occurrence": extras,
         "unique repeated feature-vector groups": n_rep_groups})
    verification = _verification(
        4, f"{rows_in_rep:,} rows in {n_rep_groups:,} repeated groups ({extras:,} beyond first); "
           f"{n_multi:,} groups have more than one label", status,
        "Label is ignored here, so rows with identical features but different labels still count. " + why)

    console = [
        "CASE 4 - IDENTICAL FEATURE VECTORS (78 features; Label and Source_File excluded)", "-" * 60,
        f"Rows belonging to repeated groups      : {_fmt(rows_in_rep)}   (first copies + extras)",
        f"Repeated rows beyond first occurrence  : {_fmt(extras)}",
        f"Unique repeated feature-vector groups  : {_fmt(n_rep_groups)}",
        "",
        f"Groups with exactly ONE label : {_fmt(n_single)}  ({_fmt(rows_single)} rows)",
        f"Groups with MORE THAN ONE label: {_fmt(n_multi)}  ({_fmt(rows_multi)} rows)  -> these are Case 5",
        "", "Label-wise statistics:", *_table_lines(label_stats),
        "", "Largest repeated groups:", *_table_lines(group_summary[
            ["group_id", "group_size", "n_unique_labels", "label_counts", "n_source_files", "first_df_index"]], 10),
        "", scope_note, "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"rows_in_repeated_groups": rows_in_rep, "repeated_rows_beyond_first": extras,
                    "unique_repeated_groups": n_rep_groups, "single_label_groups": n_single,
                    "multi_label_groups": n_multi},
        "reports": reports, "full_record_exports": full_exports,
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 5: Feature-vector conflicts (same 78 features, different Label)
# --------------------------------------------------------------------------- #
def analyze_case5_feature_vector_conflicts(df: pd.DataFrame, shared: Optional[dict] = None,
                                           export_full_records: bool = False) -> dict:
    """Recalculate and verify the reported 82,870 feature-vector conflicts."""
    shared = {} if shared is None else shared
    gi = _feature_groups(df, shared)
    info = _repeated_group_label_info(df, shared)
    counts = gi.counts
    label_table, source_table = info["label_table"], info["source_table"]
    index_values = df.index.to_numpy()

    conflict_ids = label_table.index[label_table["n_distinct"] > 1].to_numpy()
    n_conf_groups = len(conflict_ids)
    rows_in_conf = int(counts[conflict_ids].sum())
    extras = rows_in_conf - n_conf_groups

    lab = label_table.reindex(conflict_ids)
    src = source_table.reindex(conflict_ids)
    first_pos = gi.order[gi.starts[conflict_ids]]
    group_sizes = counts[conflict_ids]

    # indices of each group (capped, and the cap is flagged - never silent)
    index_text, complete = [], []
    for g, size in zip(conflict_ids, group_sizes):
        members = gi.members(int(g), MAX_INDICES_PER_GROUP)
        index_text.append(SEP.join(str(v) for v in index_values[members]))
        complete.append(int(size) <= MAX_INDICES_PER_GROUP)

    conflicts = pd.DataFrame({
        "group_id": conflict_ids,
        "group_size": group_sizes,
        "n_unique_labels": lab["n_distinct"].to_numpy(),
        "label_combination": lab["values"].to_numpy(),
        "label_counts": lab["values_with_counts"].to_numpy(),
        "n_source_files": src["n_distinct"].to_numpy(),
        "source_files": src["values"].to_numpy(),
        "df_indices": index_text,
        f"df_indices_complete(<={MAX_INDICES_PER_GROUP})": complete,
    })
    feature_values = (df.iloc[first_pos][_feature_columns(df)].reset_index(drop=True)
                      if n_conf_groups else pd.DataFrame(columns=_feature_columns(df)))
    conflicts = pd.concat([conflicts, feature_values], axis=1)
    conflicts = conflicts.sort_values(["group_size", "group_id"], ascending=[False, True]).reset_index(drop=True)

    # --- label combinations ---
    if n_conf_groups:
        combo_df = pd.DataFrame({"label_combination": lab["values"].to_numpy(),
                                 "n_unique_labels": lab["n_distinct"].to_numpy(),
                                 "group_size": group_sizes})
        combos = (combo_df.groupby("label_combination", sort=False)
                  .agg(n_unique_labels=("n_unique_labels", "first"),
                       conflict_groups=("group_size", "size"), rows=("group_size", "sum"))
                  .reset_index().sort_values(["conflict_groups", "rows"], ascending=False).reset_index(drop=True))
        combos["pct_of_conflict_groups"] = combos["conflict_groups"] / n_conf_groups * 100
        labels_per_group_dist = (lab["n_distinct"].value_counts().sort_index()
                                 .rename_axis("unique_labels_in_group").reset_index(name="groups"))
    else:
        combos = pd.DataFrame(columns=["label_combination", "n_unique_labels", "conflict_groups",
                                       "rows", "pct_of_conflict_groups"])
        labels_per_group_dist = pd.DataFrame(columns=["unique_labels_in_group", "groups"])

    reports = {"feature_vector_conflicts.csv": conflicts,
               "feature_vector_conflict_label_combinations.csv": combos}
    full_exports = []
    if export_full_records:
        mask = np.zeros(gi.n_groups, dtype=bool)
        mask[conflict_ids] = True
        all_pos, all_gid = _all_group_member_positions(gi, mask)
        full_exports.append({"filename": "feature_vector_conflict_records.csv", "positions": all_pos,
                             "group_ids": all_gid, "group_sizes": counts[all_gid]})
        scope_note = (f"feature_vector_conflicts.csv lists EVERY conflicting group (feature values of the first "
                      f"row + up to {MAX_INDICES_PER_GROUP} indices; see the '..._complete' column). "
                      f"feature_vector_conflict_records.csv will hold ALL {len(all_pos):,} rows.")
    else:
        scope_note = (f"feature_vector_conflicts.csv lists EVERY conflicting group (feature values of the first "
                      f"row + up to {MAX_INDICES_PER_GROUP} indices; see the '..._complete' column). Use "
                      f"export_full_records=True to also write all {rows_in_conf:,} individual rows.")

    reported = PREVIOUS_FINDINGS[5]["reported"]
    status, why = _compare_counts(
        reported, "unique conflicting feature-vector groups", n_conf_groups,
        {"rows belonging to conflicting groups": rows_in_conf,
         "rows beyond the first in conflicting groups": extras})
    verification = _verification(
        5, f"{n_conf_groups:,} conflicting groups containing {rows_in_conf:,} rows "
           f"({extras:,} beyond the first of each group)", status,
        "A conflict is one feature vector that appears with 2+ different labels. " + why)

    console = [
        "CASE 5 - FEATURE-VECTOR CONFLICTS (same 78 features, different Label)", "-" * 60,
        f"Unique conflicting groups              : {_fmt(n_conf_groups)}",
        f"Rows belonging to conflicting groups   : {_fmt(rows_in_conf)}",
        f"Rows beyond first in conflicting groups: {_fmt(extras)}",
        "", "Do not mix these up: groups count DISTINCT feature vectors; rows count every record sharing them.",
        "", "Unique labels per conflicting group:", *_table_lines(labels_per_group_dist),
        "", "Most frequent conflicting label combinations:",
        *_table_lines(combos[["label_combination", "conflict_groups", "rows", "pct_of_conflict_groups"]]
                      if n_conf_groups else combos, 10),
        "", "Example conflicts (largest groups):",
        *_table_lines(conflicts[["group_id", "group_size", "label_counts", "source_files", "df_indices"]]
                      if n_conf_groups else conflicts, 5),
        "", scope_note, "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"conflicting_groups": n_conf_groups, "rows_in_conflicting_groups": rows_in_conf,
                    "rows_beyond_first_in_conflicting_groups": extras},
        "reports": reports, "full_record_exports": full_exports,
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 6: Zero-variance features
# --------------------------------------------------------------------------- #
def analyze_case6_zero_variance(df: pd.DataFrame, shared: Optional[dict] = None) -> dict:
    """Recalculate and verify the reported 8 zero-variance features.

    Zero variance = exactly ONE unique non-null value (pandas nunique(dropna=True)).
    Note: +inf / -inf count as values, so a column holding one number plus some
    inf values has 2 unique values and is NOT zero-variance by this definition.
    """
    n_rows = len(df)
    feature_cols = set(_feature_columns(df))
    feat_records, meta_records = [], []
    for position, name in enumerate(df.columns):
        series = df.iloc[:, position]
        n_unique = int(series.nunique(dropna=True))
        n_missing = int(series.isna().sum())
        constant_value, kind = None, ""
        if n_unique == 1:
            values = pd.Series(series.unique()).dropna()
            constant_value = values.iloc[0]
            kind = "all-zero" if (ptypes.is_numeric_dtype(series.dtype) and constant_value == 0) else "constant non-zero"
        elif n_unique == 0:
            kind = "all missing"
        record = {"column": name, "dtype": str(series.dtype), "n_unique_non_null": n_unique,
                  "unique_pct_of_rows": _pct(n_unique, n_rows), "n_missing": n_missing,
                  "is_zero_variance": n_unique == 1, "constant_kind": kind,
                  "constant_value": constant_value}
        (feat_records if name in feature_cols else meta_records).append(record)

    feature_summary = pd.DataFrame(feat_records).sort_values(
        ["n_unique_non_null", "column"]).reset_index(drop=True)
    metadata_summary = pd.DataFrame(meta_records)
    zero_var = feature_summary[feature_summary["is_zero_variance"]].reset_index(drop=True)
    all_zero = zero_var[zero_var["constant_kind"] == "all-zero"]
    const_nonzero = zero_var[zero_var["constant_kind"] == "constant non-zero"]
    all_null = feature_summary[feature_summary["constant_kind"] == "all missing"]
    n_zv = len(zero_var)

    reported = PREVIOUS_FINDINGS[6]["reported"]
    status, why = _compare_counts(reported, "features with exactly one unique non-null value", n_zv,
                                  {"features with at most one unique value (incl. all-missing)": n_zv + len(all_null)})
    if status == STATUS_VERIFIED:
        why += f" Features: {zero_var['column'].tolist()}."
    verification = _verification(
        6, f"{n_zv} zero-variance features ({len(all_zero)} all-zero, {len(const_nonzero)} constant non-zero)",
        status, "A feature with one value carries no information for a classifier. " + why)

    console = [
        "CASE 6 - ZERO-VARIANCE FEATURES (78 features only)", "-" * 60,
        f"Zero-variance features : {n_zv}",
        f"  all-zero             : {len(all_zero)} -> {all_zero['column'].tolist()}",
        f"  constant non-zero    : {len(const_nonzero)} -> {const_nonzero['column'].tolist()}",
        f"All-missing features   : {len(all_null)}",
        "", "Zero-variance features in detail:", *_table_lines(zero_var),
        "", "Feature-wise unique-value summary (fewest unique values first, first 15):",
        *_table_lines(feature_summary[["column", "n_unique_non_null", "n_missing", "constant_kind"]], 15),
        "", "Metadata columns (kept separate from the feature count):",
        *_table_lines(metadata_summary[["column", "dtype", "n_unique_non_null", "n_missing"]]),
        "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"zero_variance_features": n_zv, "all_zero": all_zero["column"].tolist(),
                    "constant_non_zero": const_nonzero["column"].tolist()},
        "reports": {"zero_variance_features.csv": zero_var,
                    "feature_unique_value_summary.csv": feature_summary,
                    "metadata_unique_value_summary.csv": metadata_summary},
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 7: Highly correlated feature groups
# --------------------------------------------------------------------------- #
def compute_correlation_matrix(df: pd.DataFrame, feature_columns: List[str],
                               chunk_rows: int = 250_000) -> dict:
    """Pearson correlation using ONLY rows where every feature is finite.

    Documented handling of problem values (df itself is never touched):
      * rows containing NaN or +/-inf in ANY feature are skipped (listwise deletion)
        - one common sample for every pair, so all correlations are comparable;
      * columns that are constant in that sample have an undefined correlation
        (division by zero) and are reported as NaN and excluded from pairs.
    The data is processed in chunks (two passes) so no full float copy of the
    data is ever made: peak extra memory ~ chunk_rows x features x 8 bytes.
    """
    n_rows, k = len(df), len(feature_columns)
    positions = [df.columns.get_loc(c) for c in feature_columns]

    def finite_chunks():
        for start in range(0, n_rows, chunk_rows):
            block = df.iloc[start:start + chunk_rows, positions].to_numpy(dtype="float64", na_value=np.nan)
            block = block[np.isfinite(block).all(axis=1)]       # temporary, this chunk only
            if block.shape[0]:
                yield block

    # Pass 1: count, sums (for the means), min and max (to detect constant columns)
    n_complete, sums = 0, np.zeros(k)
    mins, maxs = np.full(k, np.inf), np.full(k, -np.inf)
    for block in finite_chunks():
        n_complete += block.shape[0]
        sums += block.sum(axis=0)
        mins, maxs = np.minimum(mins, block.min(axis=0)), np.maximum(maxs, block.max(axis=0))
    if n_complete < 2:
        raise ValueError("Fewer than 2 rows with all-finite features; correlation cannot be computed.")
    means = sums / n_complete

    # Pass 2: centred cross-products (BLAS matrix multiply per chunk)
    cross = np.zeros((k, k))
    for block in finite_chunks():
        centred = block - means
        cross += centred.T @ centred
    cov = cross / (n_complete - 1)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    constant = mins == maxs
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(std, std)
    corr[constant, :] = np.nan
    corr[:, constant] = np.nan
    np.fill_diagonal(corr, np.where(constant, np.nan, 1.0))
    corr = np.clip(corr, -1.0, 1.0)
    return {"corr": pd.DataFrame(corr, index=feature_columns, columns=feature_columns),
            "n_complete_rows": n_complete, "n_excluded_rows": n_rows - n_complete,
            "constant_columns": [c for c, flag in zip(feature_columns, constant) if flag]}


def _connected_groups(n_nodes: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    """Group nodes that are linked directly or indirectly (union-find)."""
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    involved = sorted({n for edge in edges for n in edge})
    groups: Dict[int, List[int]] = {}
    for node in involved:
        groups.setdefault(find(node), []).append(node)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def analyze_case7_high_correlation(df: pd.DataFrame, shared: Optional[dict] = None,
                                   threshold: float = CORRELATION_THRESHOLD,
                                   chunk_rows: int = 250_000) -> dict:
    """Recalculate and verify the reported 14 highly correlated feature groups."""
    features = _feature_columns(df)
    result = compute_correlation_matrix(df, features, chunk_rows)
    corr = result["corr"]
    matrix = corr.to_numpy()
    k = len(features)

    rows_i, cols_j = np.triu_indices(k, 1)
    values = matrix[rows_i, cols_j]
    selected = np.isfinite(values) & (np.abs(values) >= threshold)
    pair_i, pair_j, pair_r = rows_i[selected], cols_j[selected], values[selected]
    edges = list(zip(pair_i.tolist(), pair_j.tolist()))
    groups = _connected_groups(k, edges)
    group_of_feature = {node: gid for gid, g in enumerate(groups, start=1) for node in g}

    pairs = pd.DataFrame({
        "feature_1": [features[i] for i in pair_i], "feature_2": [features[j] for j in pair_j],
        "correlation": pair_r, "abs_correlation": np.abs(pair_r),
        "group_id": [group_of_feature[i] for i in pair_i],
    }).sort_values("abs_correlation", ascending=False).reset_index(drop=True)

    group_rows = []
    for gid, members in enumerate(groups, start=1):
        sub = pairs[pairs["group_id"] == gid]
        group_rows.append({"group_id": gid, "n_features": len(members),
                           "features": SEP.join(features[m] for m in members),
                           "n_qualifying_pairs": len(sub),
                           "max_abs_correlation": sub["abs_correlation"].max(),
                           "min_abs_correlation": sub["abs_correlation"].min()})
    group_table = pd.DataFrame(group_rows, columns=["group_id", "n_features", "features", "n_qualifying_pairs",
                                                    "max_abs_correlation", "min_abs_correlation"])
    n_pairs, n_groups, n_involved = len(pairs), len(groups), len(group_of_feature)

    reported = PREVIOUS_FINDINGS[7]["reported"]
    status, why = _compare_counts(reported, "connected groups of highly correlated features", n_groups,
                                  {"highly correlated feature pairs": n_pairs,
                                   "individual features involved": n_involved})
    why += (f" (|r| >= {threshold}; computed on {result['n_complete_rows']:,} rows with all-finite features; "
            f"{len(result['constant_columns'])} constant column(s) excluded.)")
    verification = _verification(
        7, f"{n_groups} connected groups, {n_pairs} pairs, {n_involved} features involved", status,
        "Pairs, groups and features are three different counts. " + why)

    console = [
        f"CASE 7 - HIGHLY CORRELATED FEATURES (Pearson, |r| >= {threshold})", "-" * 60,
        f"Feature pairs with |r| >= {threshold} : {n_pairs}",
        f"Connected feature groups              : {n_groups}",
        f"Individual features involved          : {n_involved} of {k}",
        "",
        "How problem values were handled (df itself is untouched):",
        f"  - rows with NaN or +/-inf in any feature skipped: {_fmt(result['n_excluded_rows'])} of {_fmt(len(df))} "
        f"({_pct(result['n_excluded_rows'], len(df)):.4f}%); {_fmt(result['n_complete_rows'])} rows used",
        f"  - constant columns (undefined correlation, excluded from pairs): "
        f"{len(result['constant_columns'])} -> {result['constant_columns']}",
        "", "Every qualifying pair:", *_table_lines(pairs, 60),
        "", "Connected groups:", *_table_lines(group_table),
        "", f"Verification: {status} - {why}",
    ]
    reports = {"high_correlation_pairs.csv": pairs, "high_correlation_groups.csv": group_table,
               "correlation_matrix.csv": corr.reset_index().rename(columns={"index": "feature"})}
    return {
        "metrics": {"pairs": n_pairs, "groups": n_groups, "features_involved": n_involved,
                    "rows_used": result["n_complete_rows"], "rows_excluded": result["n_excluded_rows"],
                    "constant_columns": result["constant_columns"]},
        "reports": reports, "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# CASE 8: Target classes and class imbalance
# --------------------------------------------------------------------------- #
def _label_quality(label: str) -> Dict[str, bool]:
    """Flags for suspicious characters in ONE label (the label itself is never changed)."""
    stripped = label.strip()
    return {
        "is_blank": stripped == "",
        "has_edge_whitespace": label != stripped,
        "has_irregular_inner_whitespace": bool(re.search(r"[^\S ]| {2,}", stripped)),
        "has_non_ascii": any(ord(ch) > 127 for ch in label),
        "has_replacement_char": "\ufffd" in label,
        "has_control_chars": any(ord(ch) < 32 or ord(ch) == 127 for ch in label),
    }


def analyze_case8_class_distribution(df: pd.DataFrame, shared: Optional[dict] = None) -> dict:
    """Recalculate and verify the reported 15 target classes with extreme imbalance."""
    shared = {} if shared is None else shared
    label_codes, label_names = _label_info(df, shared)
    source_codes, source_names = _source_info(df, shared)
    n_rows, n_src, n_lab = len(df), len(source_names), len(label_names)

    counts = np.bincount(label_codes, minlength=n_lab)
    null_count = int(counts[0])
    class_codes = [c for c in range(1, n_lab) if counts[c] > 0]
    dist = pd.DataFrame({
        "Label": [label_names[c] for c in class_codes],
        "Label_repr": [repr(label_names[c]) for c in class_codes],     # shows hidden characters
        "count": [int(counts[c]) for c in class_codes],
    }).sort_values("count", ascending=False).reset_index(drop=True)
    dist["pct_of_dataset"] = dist["count"] / n_rows * 100
    dist["cumulative_pct"] = dist["pct_of_dataset"].cumsum()
    dist.insert(0, "rank", np.arange(1, len(dist) + 1))
    n_classes = len(dist)

    majority, minority = dist.iloc[0], dist.iloc[-1]
    ratio = majority["count"] / minority["count"]
    rare = dist[dist["pct_of_dataset"] < RARE_CLASS_PCT_THRESHOLD]

    # --- label quality: exact values are reported, never standardised ---
    quality = pd.DataFrame([{"Label": lab, "Label_repr": repr(lab), **_label_quality(lab)}
                            for lab in dist["Label"]])
    key = dist["Label"].map(lambda s: re.sub(r"[^0-9a-z]+", " ", s.casefold()).strip())
    quality["similar_label_group"] = key.map(key.value_counts()).to_numpy()
    quality["possible_spelling_variant"] = quality["similar_label_group"] > 1
    flag_cols = [c for c in quality.columns if c.startswith(("is_", "has_"))] + ["possible_spelling_variant"]
    quality["any_issue"] = quality[flag_cols].any(axis=1)
    issues = quality[quality["any_issue"]]

    # --- per Source_File ---
    joint = np.bincount(source_codes * n_lab + label_codes, minlength=n_src * n_lab).reshape(n_src, n_lab)
    rows_per_file = joint.sum(axis=1)
    records = []
    for s in range(n_src):
        for c in class_codes:
            if joint[s, c]:
                records.append({"Source_File": source_names[s], "Label": label_names[c],
                                "count": int(joint[s, c]),
                                "pct_of_source_file": joint[s, c] / rows_per_file[s] * 100,
                                "pct_of_class": joint[s, c] / counts[c] * 100})
    by_source = pd.DataFrame(records).sort_values(["Source_File", "count"], ascending=[True, False]).reset_index(drop=True)

    # --- verification ---
    reported = PREVIOUS_FINDINGS[8]["reported"]
    extreme = ratio >= EXTREME_IMBALANCE_RATIO
    if n_classes != reported:
        status = STATUS_NOT
        why = f"Found {n_classes} distinct non-null labels, not {reported}."
    elif extreme:
        status = STATUS_VERIFIED
        why = (f"Exactly {reported} classes; majority:minority = {ratio:,.0f}:1 "
               f"(>= {EXTREME_IMBALANCE_RATIO:.0f}:1 is treated as extreme).")
    else:
        status = STATUS_PARTIAL
        why = (f"Exactly {reported} classes, but majority:minority is only {ratio:,.1f}:1, below the "
               f"{EXTREME_IMBALANCE_RATIO:.0f}:1 threshold used for 'extreme'.")
    if null_count:
        why += f" {null_count:,} rows have a null label."
    if len(issues):
        why += f" {len(issues)} label(s) contain suspicious characters or look like spelling variants (see label_quality_checks.csv)."
    verification = _verification(
        8, f"{n_classes} classes; majority '{majority['Label']}' {majority['pct_of_dataset']:.2f}%; "
           f"minority '{minority['Label']}' ({minority['count']:,} rows); ratio {ratio:,.0f}:1", status,
        "Imbalance is measured by the majority-to-minority ratio. " + why)

    console = [
        "CASE 8 - TARGET CLASSES AND CLASS IMBALANCE", "-" * 60,
        f"Distinct non-null labels : {n_classes}",
        f"Null labels              : {_fmt(null_count)}",
        f"Majority class           : {majority['Label']!r} - {_fmt(majority['count'])} rows "
        f"({majority['pct_of_dataset']:.2f}% of the dataset)",
        f"Minority class           : {minority['Label']!r} - {_fmt(minority['count'])} rows "
        f"({minority['pct_of_dataset']:.6f}%)",
        f"Majority : minority ratio: {ratio:,.1f} : 1",
        f"Classes below {RARE_CLASS_PCT_THRESHOLD}% of the data: {len(rare)} -> {rare['Label'].tolist()}",
        "", "Class distribution (Label_repr shows the exact original text, incl. hidden characters):",
        *_table_lines(dist[["rank", "Label_repr", "count", "pct_of_dataset", "cumulative_pct"]]),
        "", "Label quality checks:",
        *(_table_lines(issues[["Label_repr"] + [c for c in flag_cols if issues[c].any()]])
          if len(issues) else ["  No suspicious labels found."]),
        "", f"Class distribution per Source_File: {len(by_source):,} (file, class) combinations - see CSV.",
        "", f"Verification: {status} - {why}",
    ]
    return {
        "metrics": {"n_classes": n_classes, "null_labels": null_count, "majority_label": majority["Label"],
                    "minority_label": minority["Label"], "imbalance_ratio": float(ratio),
                    "majority_pct": float(majority["pct_of_dataset"]), "rare_classes": rare["Label"].tolist(),
                    "labels_with_quality_issues": issues["Label"].tolist()},
        "reports": {"class_distribution.csv": dist, "class_distribution_by_source_file.csv": by_source,
                    "label_quality_checks.csv": quality},
        "console": console, "verification": verification,
    }


# --------------------------------------------------------------------------- #
# Exporting
# --------------------------------------------------------------------------- #
def _stream_records_to_csv(df: pd.DataFrame, export: dict, path: Path, chunk: int = 100_000) -> None:
    """Write full records to CSV in chunks so only ~100k rows are copied at a time."""
    positions, gids, sizes = export["positions"], export["group_ids"], export["group_sizes"]
    if len(positions) == 0:
        _records_frame(df, positions, gids, sizes).to_csv(path, index=False)
        return
    for start in range(0, len(positions), chunk):
        part = slice(start, start + chunk)
        frame = _records_frame(df, positions[part], gids[part], sizes[part])
        frame.to_csv(path, mode="w" if start == 0 else "a", header=(start == 0), index=False)


def export_reports(df: pd.DataFrame, results: dict, output_dir: Union[str, Path]) -> List[Path]:
    """Write every report table (and optional full-record files) as CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for key, value in results.items():
        if not (isinstance(value, dict) and "reports" in value):
            continue
        for filename, table in value["reports"].items():
            table.to_csv(out / filename, index=False)
            written.append(out / filename)
        for export in value.get("full_record_exports", []):
            _stream_records_to_csv(df, export, out / export["filename"])
            written.append(out / export["filename"])
    if "verification_summary" in results:
        results["verification_summary"].to_csv(out / "verification_summary.csv", index=False)
        written.append(out / "verification_summary.csv")
    return written


# --------------------------------------------------------------------------- #
# Master function
# --------------------------------------------------------------------------- #
CASE_KEYS = {1: "case1_missing_values", 2: "case2_infinite_values", 3: "case3_exact_duplicates",
             4: "case4_repeated_feature_vectors", 5: "case5_feature_vector_conflicts",
             6: "case6_zero_variance", 7: "case7_high_correlation", 8: "case8_class_distribution"}


def analyze_dataset_integrity(df: pd.DataFrame,
                              output_dir: Optional[Union[str, Path]] = None,
                              export: bool = True,
                              export_full_records: bool = False,
                              max_example_groups: int = 20,
                              max_rows_per_example_group: int = 5,
                              correlation_threshold: float = CORRELATION_THRESHOLD,
                              cases: Optional[Iterable[int]] = None,
                              verbose: bool = True,
                              continue_on_error: bool = True) -> dict:
    """Run the eight verification analyses and return everything in one dictionary.

    Parameters
    ----------
    df                         : consolidated DataFrame (never modified).
    output_dir                 : default results/dataset_integrity_analysis/
    export                     : write the CSV reports (False = only return them).
    export_full_records        : False -> record-level CSVs hold EXAMPLES only;
                                 True  -> they hold EVERY affected row (large files).
    max_example_groups         : how many of the largest groups to show as examples.
    max_rows_per_example_group : rows shown per example group.
    correlation_threshold      : |r| cut-off for Case 7.
    cases                      : e.g. [1, 2, 6] to run only some cases (default all).
    continue_on_error          : if a case crashes, record the error and continue.

    Returns a dict with one entry per case ('case1_missing_values', ...), plus
    'verification_summary' (DataFrame), 'runtime_seconds', 'errors' and
    'exported_files'.
    """
    _validate_input(df)
    selected = sorted(set(cases)) if cases is not None else list(CASE_KEYS)
    unknown = [c for c in selected if c not in CASE_KEYS]
    if unknown:
        raise ValueError(f"Unknown case number(s): {unknown}. Valid cases are 1-8.")

    before = _structure_fingerprint(df)
    n_features = len(_feature_columns(df))
    notes = []
    if df.shape != (EXPECTED_ROWS, EXPECTED_TOTAL_COLUMNS):
        notes.append(f"NOTE: shape {df.shape[0]:,} x {df.shape[1]} differs from the expected "
                     f"{EXPECTED_ROWS:,} x {EXPECTED_TOTAL_COLUMNS}.")
    if n_features != EXPECTED_FEATURE_COUNT:
        notes.append(f"NOTE: {n_features} feature columns found, expected {EXPECTED_FEATURE_COUNT}.")

    shared: dict = {}
    runners: Dict[int, Callable[[], dict]] = {
        1: lambda: analyze_case1_missing_values(df, shared),
        2: lambda: analyze_case2_infinite_values(df, shared),
        3: lambda: analyze_case3_exact_duplicates(df, shared, export_full_records,
                                                  max_example_groups, max_rows_per_example_group),
        4: lambda: analyze_case4_repeated_feature_vectors(df, shared, export_full_records,
                                                          max_example_groups, max_rows_per_example_group),
        5: lambda: analyze_case5_feature_vector_conflicts(df, shared, export_full_records),
        6: lambda: analyze_case6_zero_variance(df, shared),
        7: lambda: analyze_case7_high_correlation(df, shared, correlation_threshold),
        8: lambda: analyze_case8_class_distribution(df, shared),
    }

    results: dict = {"runtime_seconds": {}, "errors": {}}
    verification_rows = []
    if verbose:
        print("=" * 90)
        print("DATASET INTEGRITY AND EDA VERIFICATION (read-only; the DataFrame is not modified)")
        print("=" * 90)
        print(f"Input: {df.shape[0]:,} rows x {df.shape[1]} columns")
        for note in notes:
            print(note)

    for case in selected:
        started = time.time()
        try:
            result = runners[case]()
            results[CASE_KEYS[case]] = result
            verification_rows.append(result["verification"])
            if verbose:
                print("\n" + "\n".join(result["console"]))
        except Exception as error:                      # report, then decide whether to continue
            if not continue_on_error:
                raise
            results["errors"][case] = f"{type(error).__name__}: {error}"
            verification_rows.append(_verification(
                case, "could not be calculated", STATUS_NOT,
                f"The analysis failed with {type(error).__name__}: {error}. This is NOT a data finding."))
            if verbose:
                print(f"\nCASE {case} FAILED: {type(error).__name__}: {error}")
                print(traceback.format_exc(limit=3))
        results["runtime_seconds"][case] = round(time.time() - started, 1)

    summary = pd.DataFrame(verification_rows)
    results["verification_summary"] = summary

    if _structure_fingerprint(df) != before:
        raise RuntimeError("The analyzer changed the DataFrame - this is a bug.")

    if verbose:
        print("\n" + "=" * 90)
        print("OVERALL VERIFICATION SUMMARY")
        print("=" * 90)
        for _, row in summary.iterrows():
            print(f"\n{row['Case']}")
            print(f"  Previously reported : {row['Previously Reported Finding']}")
            print(f"  Actual finding      : {row['Actual Finding']}")
            print(f"  Status              : {row['Verification Status']}")
            print(f"  Explanation         : {row['Explanation']}")
        print("\nRuntime per case (s):", results["runtime_seconds"])
        print("DataFrame check: unchanged (shape, columns, dtypes and a value sample are identical).")

    if export:
        paths = export_reports(df, results, output_dir or DEFAULT_OUTPUT_DIR)
        results["exported_files"] = paths
        if verbose:
            print(f"\nReports saved to: {output_dir or DEFAULT_OUTPUT_DIR}")
            for p in paths:
                print(f"  {p.name}  ({p.stat().st_size / 1024:,.0f} KB)")
            if not export_full_records:
                print("\nNOTE: record-level CSVs contain EXAMPLES only. "
                      "Run with export_full_records=True to export every affected row.")
    return results


if __name__ == "__main__":
    # Terminal test:  python -m preprocessing.dataset_integrity_analyzer
    import sys

    sys.path.append(str(PROJECT_ROOT))
    from preprocessing.data_loader import load_and_consolidate

    analyze_dataset_integrity(load_and_consolidate())