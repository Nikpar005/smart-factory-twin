"""Υπολογίζει προβλέψεις RUL εκτός δείγματος (GroupKFold ανά κινητήρα) για τα δεδομένα εκπαίδευσης.

Ίδια διαδικασία με το notebook 03. Το αποτέλεσμα χρησιμοποιείται από το dashboard για τη σύγκριση
στρατηγικών συντήρησης, ώστε να ενημερώνεται άμεσα όταν αλλάζουν τα κόστη.
Εκτέλεση:  python src/make_oof.py
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from data import load_train, useful_features

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "oof_rul.csv"

train = load_train()
features = useful_features(train)
oof = np.zeros(len(train))
for tr, va in GroupKFold(n_splits=5).split(train, groups=train["unit"]):
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42)
    model.fit(train.iloc[tr][features], train.iloc[tr]["RUL"])
    oof[va] = model.predict(train.iloc[va][features])

train["RUL_pred"] = oof
train["RUL_smooth"] = train.groupby("unit")["RUL_pred"].transform(lambda s: s.rolling(5).mean())
OUT.parent.mkdir(parents=True, exist_ok=True)
train[["unit", "cycle", "RUL", "RUL_pred", "RUL_smooth"]].round(3).to_csv(OUT, index=False)
print("saved", OUT, len(train), "rows")
