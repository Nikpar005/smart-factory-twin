"""Φόρτωση και προεπεξεργασία του NASA C-MAPSS (FD001)."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS

# Ανώτατο όριο RUL: ένας υγιής κινητήρας δεν δείχνει ακόμα φθορά.
RUL_CAP = 125


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / name, sep=r"\s+", header=None, names=COLUMNS)


def load_train() -> pd.DataFrame:
    """Train: κάθε κινητήρας τρέχει μέχρι τη βλάβη. Προσθέτει τη στήλη RUL."""
    df = _read("train_FD001.txt")
    last = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (last - df["cycle"]).clip(upper=RUL_CAP)
    return df


def load_test() -> tuple[pd.DataFrame, pd.Series]:
    """Test: οι σειρές κόβονται πριν τη βλάβη. Επιστρέφει δεδομένα και την
    πραγματική RUL στον τελευταίο κύκλο κάθε κινητήρα."""
    df = _read("test_FD001.txt")
    rul = pd.read_csv(RAW / "RUL_FD001.txt", header=None, names=["RUL"])["RUL"]
    rul.index = np.arange(1, len(rul) + 1)
    rul.index.name = "unit"
    return df, rul.clip(upper=RUL_CAP)


def constant_sensors(df: pd.DataFrame) -> list[str]:
    """Αισθητήρες και ρυθμίσεις που μένουν (σχεδόν) σταθεροί στο train."""
    cols = SETTINGS + SENSORS
    return [c for c in cols if df[c].std() < 1e-6]


def useful_features(train: pd.DataFrame) -> list[str]:
    dead = set(constant_sensors(train))
    return [c for c in SETTINGS + SENSORS if c not in dead]
