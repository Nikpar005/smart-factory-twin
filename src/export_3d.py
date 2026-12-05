"""Εξάγει από το twin τα δεδομένα για την οπτικοποίηση 3D (docs/data.json).

Τρεις «κόσμοι» με τις ίδιες μηχανές και τους ίδιους τυχαίους αριθμούς:
  A  συντήρηση στη Συναρμολόγηση όταν το twin δώσει προειδοποίηση
  B  καμία συντήρηση: η Συναρμολόγηση χαλάει
  C  όπως το A, αλλά με τυχαία βλάβη στην Κοπή
Για κάθε ώρα t κρατιέται η κατάσταση κάθε σταθμού, τα προϊόντα στη γραμμή και οι ουρές (SimPy).
Εκτέλεση:  python src/export_3d.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shap
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RUL_CAP, load_test, load_train, useful_features  # noqa: E402
from line_sim import STATIONS, extra_all_stations, simulate_line  # noqa: E402

THETA, WARN, H = 11, 20, 236
DOWN_M, DOWN_F = 2, 8
REPAIR_M, REPAIR_F, DELAY = 500, 3000, 4.0
TARGETS = {"Κοπή": 100, "Συναρμολόγηση": 7, "Έλεγχος": 65, "Συσκευασία": 120}

train = load_train()
test, rul_final = load_test()
features = useful_features(train)
model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(train[features], train["RUL"])
test = test.copy()
test["pred"] = model.predict(test[features])
test["ps"] = test.groupby("unit")["pred"].transform(lambda s: s.rolling(5, min_periods=1).mean())

units = sorted(test["unit"].unique())
lengths = test.groupby("unit")["cycle"].max()
assign, used = {}, set()
for name, tg in TARGETS.items():
    pool = [u for u in units if lengths[u] >= 100 and u not in used]
    assign[name] = 34 if name == "Συναρμολόγηση" else min(pool, key=lambda u: abs(int(rul_final[u]) - tg))
    used.add(assign[name])
eng = {s: test[test["unit"] == assign[s]].reset_index(drop=True) for s in STATIONS}
n = {s: len(eng[s]) for s in STATIONS}
Tmax = max(n.values())
shift = {s: Tmax - n[s] for s in STATIONS}


def state(s, t, orders):
    """Κατάσταση του σταθμού s την ώρα t: (est, true, level, cycle). Οι μηχανές τελειώνουν μαζί την ώρα Tmax."""
    mine = [(t0, d, k) for (s_, t0, d, k) in orders if s_ == s and t0 <= t]
    down, start = None, shift[s]
    if mine:
        t0, d, k = max(mine)
        if t < t0 + d:
            down = k
        start = t0 + d - 1  # μετά την επισκευή η μηχανή ξαναρχίζει από τον κύκλο 1
    c_raw = t - start
    c = int(np.clip(c_raw, 1, n[s]))
    rf = int(rul_final[assign[s]])
    true_raw = rf + (n[s] - c_raw)  # μπορεί να γίνει ≤ 0: τότε η μηχανή χαλάει
    est = float(eng[s]["ps"].iloc[c - 1]) if c_raw <= n[s] else max(0.0, float(true_raw))
    true = int(min(true_raw, RUL_CAP))
    if down:
        level = down
    elif est <= THETA:
        level = "alarm"
    elif est <= THETA + WARN:
        level = "warn"
    else:
        level = "ok"
    return est, true, level, c, true_raw


def first_t(s, orders, pred):
    for t in range(1, H + 1):
        if pred(state(s, t, orders)):
            return t
    return None


# --- προσδιορισμός των γεγονότων ---
t_warn = first_t("Συναρμολόγηση", [], lambda r: r[2] in ("warn", "alarm"))
t_order = t_warn + 2
true_at_order = state("Συναρμολόγηση", t_order, [])[1]
t_fail = first_t("Συναρμολόγηση", [], lambda r: r[4] <= 0)  # στον κόσμο B
orders_A = [("Συναρμολόγηση", t_order, DOWN_M, "maint")]
orders_B = [("Συναρμολόγηση", t_fail, DOWN_F, "fail")]
t_cut = t_order + DOWN_M + 1
orders_C = orders_A + [("Κοπή", t_cut, DOWN_F, "fail")]


def world(orders):
    ev = [(s, t0, d) for s, t0, d, _ in orders]
    sim = simulate_line(ev, H, seed=0)
    st = {s: [] for s in STATIONS}
    for t in range(0, H + 1):
        for s in STATIONS:
            est, true, level, c, _ = state(s, max(t, 1), orders)
            st[s].append([round(est, 1), level, c])
    return dict(
        orders=[dict(station=s, t=t0, dur=d, kind=k) for s, t0, d, k in orders],
        state=st,
        wip=[round(float(x), 2) for x in sim["wip"]],
        queues={s: [round(float(x), 2) for x in sim["queues"][s]] for s in STATIONS},
    )


extra_m, extra_f = extra_all_stations(DOWN_M), extra_all_stations(DOWN_F)
cost_m = {s: extra_m[s][0] * DELAY + REPAIR_M for s in STATIONS}
cost_f = {s: extra_f[s][0] * DELAY + REPAIR_F for s in STATIONS}

# SHAP: 3 kυριότεροι αισθητήρες την ώρα της εντολής (Συναρμολόγηση)
c_order = state("Συναρμολόγηση", t_order, [])[3]
X = eng["Συναρμολόγηση"][features].iloc[[c_order - 1]]
sv = shap.TreeExplainer(model).shap_values(X)[0]
top = sorted(zip(features, sv, X.iloc[0].values), key=lambda x: -abs(x[1]))[:3]

# what-if: επιπλέον προϊόντα-ώρες ανά σταθμό για κάθε διάρκεια στάσης 1..16 ώρες (SimPy, μέσος όρος 6 σπόρων)
extra = {s: {} for s in STATIONS}
for h in range(1, 17):
    ex = extra_all_stations(h, n=6)
    for s in STATIONS:
        extra[s][h] = round(ex[s][0], 2)

# SHAP ανά κύκλο όταν ο σταθμός είναι σε προειδοποίηση/συναγερμό (για το ζωντανό SHAP πάνω στη μηχανή)
explainer = shap.TreeExplainer(model)
shap_at = {}
for s in STATIONS:
    d = eng[s]
    idx = [i for i in range(len(d)) if d["ps"].iloc[i] <= THETA + WARN]
    shap_at[s] = {}
    if idx:
        sv_all = explainer.shap_values(d[features].iloc[idx])
        for r, i in enumerate(idx):
            tp = sorted(zip(features, sv_all[r], d[features].iloc[i].values), key=lambda x: -abs(x[1]))[:3]
            shap_at[s][i + 1] = [[f, round(float(v), 2), round(float(sh), 1)] for f, sh, v in tp]

# πραγματικοί αισθητήρες C-MAPSS (z-score) ανά σταθμό και κύκλο, για τα γραφήματα πάνω στις μηχανές
SENS = [c for c in ("s4", "s11") if c in features] or features[:2]
mu, sd = train[SENS].mean(), train[SENS].std().replace(0, 1)
sensors = {s: dict(names=SENS, z=[[round(float((eng[s][k].iloc[i] - mu[k]) / sd[k]), 2) for i in range(len(eng[s]))] for k in SENS]) for s in STATIONS}

out = dict(
    sensors=sensors, stations=STATIONS, units={k: int(v) for k, v in assign.items()}, H=H, Tmax=Tmax, theta=THETA, warn=THETA + WARN, cap=RUL_CAP,
    t_warn=t_warn, t_order=t_order, t_fail=t_fail, t_cut=t_cut, true_at_order=true_at_order,
    cost_m={s: round(v) for s, v in cost_m.items()}, cost_f={s: round(v) for s, v in cost_f.items()},
    shap=[dict(sensor=f, value=round(float(v), 2), shap=round(float(sh), 1)) for f, sh, v in top],
    extra=extra, shap_at=shap_at, params=dict(repair_m=REPAIR_M, repair_f=REPAIR_F, delay=DELAY, down_m=DOWN_M, down_f=DOWN_F),
    worlds=dict(A=world(orders_A), B=world(orders_B), C=world(orders_C)),
)
dest = Path(__file__).resolve().parents[1] / "docs"
dest.mkdir(exist_ok=True)
(dest / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("t_warn", t_warn, "t_order", t_order, "t_fail", t_fail, "true_at_order", true_at_order, "size", (dest / "data.json").stat().st_size)
