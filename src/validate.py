"""Επικύρωση του twin για την αναφορά: ακρίβεια RUL, αποτέλεσμα πολιτικών συντήρησης και ευαισθησία.

Εκτέλεση:  python src/validate.py   ->  reports/validation.md + reports/figures/*.png
Η πολιτική αξιολογείται στα 100 train κινητήρες με προβλέψεις εκτός δείγματος (oof_rul.csv),
γιατί μόνο εκεί ξέρουμε πότε χαλάει πραγματικά ο κινητήρας.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from baseline import nasa_score
from data import RUL_CAP, load_test, load_train, useful_features

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C_PLAN, C_FAIL = 1022, 10870  # Συναρμολόγηση: προγραμματισμένη στάση / βλάβη (€, από το twin)

# ---- 1. Ακρίβεια RUL στο test (τελευταίος κύκλος κάθε κινητήρα) ----
train = load_train()
test, rul_true = load_test()
feats = useful_features(train)
last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
y = rul_true.loc[last.index].to_numpy()
life = train.groupby("unit")["cycle"].max()
models = {
    "Ηλικία (RUL = μέση ζωή − κύκλος)": np.clip(life.mean() - last["cycle"].to_numpy(), 0, RUL_CAP),
    "Γραμμική παλινδρόμηση (Ridge)": Ridge(alpha=1.0).fit(train[feats], train["RUL"]).predict(last[feats]),
    "Random forest (twin)": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42)
    .fit(train[feats], train["RUL"]).predict(last[feats]),
}
rows = [(k, float(np.sqrt(np.mean((np.clip(p, 0, RUL_CAP) - y) ** 2))), nasa_score(y, np.clip(p, 0, RUL_CAP))) for k, p in models.items()]
acc = pd.DataFrame(rows, columns=["Μοντέλο", "RMSE", "NASA score"])

# ---- 2. Πολιτικές συντήρησης στα train (oof) ----
oof = pd.read_csv(ROOT / "data" / "processed" / "oof_rul.csv")
g = {u: d.sort_values("cycle") for u, d in oof.groupby("unit")}


def policy(theta=11, c_fail=C_FAIL, c_plan=C_PLAN, kind="twin", interval=None):
    cost, prevented, wasted = [], 0, []
    for u, d in g.items():
        n = len(d)
        if kind == "run_to_failure":
            trig = None
        elif kind == "fixed":
            trig = interval if interval < n else None
        else:
            hit = np.where(d["RUL_smooth"].to_numpy() <= theta)[0]
            trig = int(hit[0]) + 1 if len(hit) else None
        if trig is None or trig >= n:
            cost.append(c_fail)
        else:
            cost.append(c_plan); prevented += 1; wasted.append(n - trig)
    return float(np.mean(cost)), prevented / len(g), float(np.mean(wasted)) if wasted else 0.0


pol = []
for name, kw in [("Χωρίς συντήρηση (run-to-failure)", dict(kind="run_to_failure")),
                 ("Σταθερό διάστημα (150 κύκλοι)", dict(kind="fixed", interval=150)),
                 ("Σταθερό διάστημα (190 κύκλοι)", dict(kind="fixed", interval=190)),
                 ("Twin (RF, θ = 11)", dict(kind="twin", theta=11)),
                 ("Twin (RF, θ = 20)", dict(kind="twin", theta=20))]:
    c, p, w = policy(**kw)
    pol.append((name, round(c), f"{100 * p:.0f}%", round(w, 1)))
pol = pd.DataFrame(pol, columns=["Πολιτική", "Μέσο κόστος/κινητήρα (€)", "Βλάβες που αποφεύχθηκαν", "Χαμένη ζωή (κύκλοι)"])

# ---- 3. Ευαισθησία ----
thetas = np.arange(0, 51, 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for mult in (0.5, 1.0, 2.0):
    ax[0].plot(thetas, [policy(theta=t, c_fail=C_FAIL * mult)[0] for t in thetas], marker="o", ms=3, label=f"κόστος βλάβης ×{mult:g}")
ax[0].set_xlabel("Κατώφλι θ (προβλεπόμενη RUL, κύκλοι)"); ax[0].set_ylabel("Μέσο κόστος ανά κινητήρα (€)")
ax[0].set_title("Ευαισθησία στο κατώφλι και στο κόστος βλάβης"); ax[0].legend(); ax[0].grid(alpha=0.3)
pr = [policy(theta=t)[1] * 100 for t in thetas]; wa = [policy(theta=t)[2] for t in thetas]
ax[1].plot(thetas, pr, color="tab:green", marker="o", ms=3); ax[1].set_ylabel("Βλάβες που αποφεύχθηκαν (%)", color="tab:green")
ax[1].set_xlabel("Κατώφλι θ"); ax2 = ax[1].twinx(); ax2.plot(thetas, wa, color="tab:red", marker="s", ms=3); ax2.set_ylabel("Χαμένη ζωή (κύκλοι)", color="tab:red")
ax[1].set_title("Αντιστάθμιση: ασφάλεια έναντι σπατάλης ζωής"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "sensitivity_theta.png", dpi=150)
best = min(thetas, key=lambda t: policy(theta=t)[0])

md = ["# Επικύρωση του twin\n", "## 1. Ακρίβεια εκτίμησης RUL (test FD001, 100 κινητήρες)\n", acc.round(2).to_markdown(index=False),
      "\n## 2. Πολιτικές συντήρησης (100 κινητήρες, προβλέψεις εκτός δείγματος)\n", pol.to_markdown(index=False),
      f"\nΚόστη: προγραμματισμένη στάση {C_PLAN} €, βλάβη {C_FAIL} € (σταθμός Συναρμολόγησης στο twin). Βέλτιστο θ στην αναζήτηση: {best}.\n",
      "\n## 3. Ευαισθησία\n", "![](figures/sensitivity_theta.png)\n"]
(ROOT / "reports" / "validation.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
