"""Prediction-file helpers for Stage 2.

The organisers score the test-set prediction files, so these helpers do
two things: (1) validate a prediction frame against the test keys before
anything is written, and (2) write it in the required format.

Validation rules (fail loudly, never silently fix):
- every test key present exactly once (no missing keys, no duplicates)
- no NaN / null values anywhere
- predicted values inside the valid range for the target
  (class labels must be one of the known labels; energies >= 0)
"""
import pandas as pd


def validate_predictions(pred_df, key_df, key_cols, value_checks, expected_rows=None):
    """Validate pred_df against the test keys in key_df.

    pred_df: DataFrame with key_cols + predicted columns.
    key_df: DataFrame holding the test keys (key_cols).
    key_cols: list of column names that identify a row.
    value_checks: {pred_col: callable(series) -> bool} — each must
        return True for the column to pass (e.g. no NaNs, in range).
    expected_rows: when the prediction file legitimately has fewer rows
        than the test file (e.g. P3 inspections: 10,133 distinct
        (consumer_id, inspection_date) keys from 10,140 test rows),
        pass the distinct-key count here. The prediction keys must then
        equal exactly the distinct test keys. When None (default), the
        prediction must have exactly one row per test row.

    Returns a dict of checks. Raises ValueError on the first failure.
    """
    checks = {}
    if list(pred_df.columns[: len(key_cols)]) != list(key_cols):
        raise ValueError(f"Prediction file must start with key columns {key_cols}")

    key_pred = pred_df[key_cols].astype(str).agg("|".join, axis=1)
    key_test = key_df[key_cols].astype(str).agg("|".join, axis=1)

    checks["n_pred"] = int(len(pred_df))
    checks["n_test"] = int(len(key_test))
    if expected_rows is not None:
        checks["n_expected_distinct_keys"] = int(expected_rows)
        distinct_test = key_test.drop_duplicates()
        if len(distinct_test) != expected_rows:
            raise ValueError(
                f"Test file has {len(distinct_test)} distinct keys, "
                f"but expected_rows={expected_rows}"
            )
        if len(pred_df) != expected_rows:
            raise ValueError(
                f"Row count mismatch: predictions have {len(pred_df)} rows, "
                f"expected {expected_rows} distinct keys"
            )
        key_test = distinct_test
    elif len(pred_df) != len(key_test):
        raise ValueError(
            f"Row count mismatch: predictions have {len(pred_df)} rows, "
            f"test has {len(key_test)}"
        )
    if key_pred.duplicated().any():
        raise ValueError("Duplicate keys in predictions")
    missing = set(key_test) - set(key_pred)
    extra = set(key_pred) - set(key_test)
    if missing:
        raise ValueError(f"{len(missing)} test keys missing from predictions")
    if extra:
        raise ValueError(f"{len(extra)} prediction keys not in test")
    checks["keys_match"] = True

    for col, check in value_checks.items():
        if col not in pred_df.columns:
            raise ValueError(f"Missing predicted column: {col}")
        if pred_df[col].isna().any():
            raise ValueError(f"NaN values in predicted column: {col}")
        if not bool(check(pred_df[col])):
            raise ValueError(f"Value check failed for column: {col}")
        checks[f"{col}_ok"] = True
    return checks


def write_predictions(pred_df, path):
    """Write a validated prediction DataFrame to CSV (no index)."""
    pred_df.to_csv(path, index=False)
    return path


def labels_check(allowed_labels):
    """Value check: every value must be one of the known class labels."""
    allowed = set(allowed_labels)

    def check(series):
        return set(series.astype(str)) <= allowed

    return check


def non_negative_check(series):
    """Value check: all values >= 0 and finite."""
    return bool((series >= 0).all() and series.notna().all())
