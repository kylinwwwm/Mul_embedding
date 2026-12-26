"""Universal data loader supporting .csv, .xlsx, .xls, .txt, and .npy."""
import os
import numpy as np
import pandas as pd


def load_multivariate_data(path, has_header="auto", cols=None, max_rows=None):
    """Load multivariate time series as float64 2D array (N, k).

    Parameters
    ----------
    path : str
        Path to .csv, .xlsx, .xls, .txt, or .npy file.
    has_header : 'auto' | bool
        Whether the file contains a header row.
    cols : list[int] | None
        Optional subset of column indices to keep.
    max_rows : int | None
        Optional cap on number of rows.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        var_names = [f"Var {i+1}" for i in range(arr.shape[1])]
    elif ext in (".xlsx", ".xls"):
        header = 0 if has_header is True else None
        df = pd.read_excel(path, header=header)
        if has_header == "auto":
            # Check if first row is non-numeric string headers
            first_row_num = pd.to_numeric(df.iloc[0], errors="coerce")
            if first_row_num.isna().mean() > 0.5:
                df.columns = [str(c) for c in df.iloc[0]]
                df = df.iloc[1:].reset_index(drop=True)
            else:
                df.columns = [f"Var {i+1}" for i in range(df.shape[1])]
        else:
            df.columns = [str(c) for c in df.columns]
        df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
        var_names = list(df.columns)
        arr = df.values.astype(float)
    else:
        # CSV / TXT
        header = 0 if has_header is True else None
        df = pd.read_csv(path, header=header, sep=None, engine="python")
        if has_header == "auto":
            first_row_num = pd.to_numeric(df.iloc[0], errors="coerce")
            if first_row_num.isna().mean() > 0.5:
                df.columns = [str(c) for c in df.iloc[0]]
                df = df.iloc[1:].reset_index(drop=True)
            else:
                df.columns = [f"Var {i+1}" for i in range(df.shape[1])]
        else:
            df.columns = [str(c) for c in df.columns]
        df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0, how="any")
        var_names = list(df.columns)
        arr = df.values.astype(float)

    if cols is not None:
        arr = arr[:, cols]
        var_names = [var_names[c] for c in cols]
    if max_rows is not None and len(arr) > max_rows:
        arr = arr[:max_rows]
    return arr, var_names


def add_gaussian_noise(data, noise_level=0.0, seed=42):
    """Add i.i.d. Gaussian noise scaled by noise_level * std(each channel)."""
    if noise_level <= 0.0:
        return data.copy()
    rng = np.random.default_rng(seed)
    sig_std = np.std(data, axis=0)
    return data + rng.normal(0.0, noise_level * sig_std, size=data.shape)
