"""Load the raw C-MAPSS FD001 files and attach the Remaining Useful Life (RUL) label.

Each engine's run is recorded until failure in the training file, so RUL is just
"cycles left before the max cycle seen for that engine". The test file is
right-censored (each engine's trace stops before failure); the true remaining
life for the last recorded cycle is given separately in the RUL file, so RUL at
any earlier cycle is that tail value plus however many cycles remain until the
trace's last recorded cycle.
"""

from pathlib import Path

import pandas as pd

from . import config

RAW_COLUMNS = ["engine_id", "cycle", "setting1", "setting2", "setting3"] + [
    f"s{i}" for i in range(1, 22)
]


def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    df.columns = RAW_COLUMNS[: df.shape[1]]
    return df


def load_train(path: Path | None = None, rul_cap: int | None = config.RUL_CAP) -> pd.DataFrame:
    """Training set: full run-to-failure traces, RUL derived from each engine's own end.

    ``rul_cap`` clips the label (see ``config.RUL_CAP``); pass ``None`` to disable.
    """
    df = _read_raw(path or config.TRAIN_FILE)
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    if rul_cap is not None:
        df["RUL"] = df["RUL"].clip(upper=rul_cap)
    return df


def load_test(test_path: Path | None = None, rul_path: Path | None = None) -> pd.DataFrame:
    """Held-out set: censored traces, RUL derived from the official RUL_FD001 tail values."""
    df = _read_raw(test_path or config.TEST_FILE)
    rul_tail = pd.read_csv(rul_path or config.RUL_FILE, header=None, names=["RUL_tail"])
    rul_tail.index = rul_tail.index + 1  # engine_id is 1-indexed

    last_cycle_seen = df.groupby("engine_id")["cycle"].transform("max")
    tail_for_row = df["engine_id"].map(rul_tail["RUL_tail"])
    df["RUL"] = tail_for_row + (last_cycle_seen - df["cycle"])
    return df
