"""Baseline μοντέλο RUL (random forest) και πρώτα γραφήματα."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from data import RUL_CAP, load_test, load_train, useful_features

FIG = __import__("pathlib").Path(__file__).resolve().parents[1] / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def nasa_score(y_true, y_pred):
    """Scoring function της NASA: τιμωρεί περισσότερο τις καθυστερημένες προβλέψεις."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def main():
    train = load_train()
    test, rul_true = load_test()
    feats = useful_features(train)
    print(f"Χρήσιμα features: {len(feats)} από 24 -> {feats}")

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(train[feats], train["RUL"])

    # Αξιολόγηση: τελευταίος κύκλος κάθε κινητήρα του test
    last = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
    pred = rf.predict(last[feats])
    y = rul_true.loc[last.index].to_numpy()
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    print(f"RMSE (test, RUL cap={RUL_CAP}): {rmse:.2f}")
    print(f"NASA score: {nasa_score(y, pred):.0f}")

    # Γράφημα 1: ένας κινητήρας μέχρι τη βλάβη (4 αισθητήρες που αλλάζουν πολύ)
    unit = train[train["unit"] == 1]
    show = ["s2", "s7", "s11", "s15"]
    fig, axes = plt.subplots(len(show), 1, figsize=(8, 7), sharex=True)
    for ax, s in zip(axes, show):
        ax.plot(unit["cycle"], unit[s], lw=1.2)
        ax.set_ylabel(s)
    axes[-1].set_xlabel("Κύκλος λειτουργίας")
    fig.suptitle("Κινητήρας 1: αισθητήρες μέχρι τη βλάβη")
    fig.tight_layout()
    fig.savefig(FIG / "engine1_sensors.png", dpi=150)

    # Γράφημα 2: πρόβλεψη vs πραγματική RUL
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, pred, s=18)
    ax.plot([0, RUL_CAP], [0, RUL_CAP], "k--", lw=1)
    ax.set_xlabel("Πραγματική RUL")
    ax.set_ylabel("Προβλεπόμενη RUL")
    ax.set_title(f"Random forest baseline (RMSE {rmse:.1f})")
    fig.tight_layout()
    fig.savefig(FIG / "baseline_pred_vs_true.png", dpi=150)


if __name__ == "__main__":
    main()
