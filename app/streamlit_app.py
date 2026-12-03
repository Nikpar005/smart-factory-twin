"""Smart Factory Twin: dashboard του ψηφιακού διδύμου μιας γραμμής παραγωγής.

Κάθε σταθμός της γραμμής έχει τον δικό του κινητήρα (δεδομένα NASA C-MAPSS που αναπαράγονται κύκλο προς κύκλο).
Σε κάθε κύκλο το twin εκτιμά την RUL κάθε σταθμού, προσομοιώνει την επίπτωση μιας στάσης στη γραμμή (SimPy),
προτείνει σειρά συντήρησης και εξηγεί την εκτίμηση (SHAP).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import RUL_CAP, load_test, load_train, useful_features  # noqa: E402
from line_sim import STATIONS, extra_all_stations, simulate_line  # noqa: E402

st.set_page_config(page_title="Smart Factory Twin", page_icon="🏭", layout="wide")

DEFAULT_SENSORS = ["s11", "s4", "s12", "s7", "s9"]
WARN_MARGIN = 20  # η προειδοποίηση ξεκινά WARN_MARGIN κύκλους πάνω από το κατώφλι θ
COLORS = {"alarm": "#dc2626", "warn": "#f59e0b", "ok": "#16a34a", "maint": "#2563eb"}
LEVEL_RANK = {"alarm": 0, "warn": 1, "ok": 2, "maint": 3}
LEVEL_LABEL = {"alarm": "Συναγερμός", "warn": "Προειδοποίηση", "ok": "Κανονικά", "maint": "Σε συντήρηση"}
RECENT_H = 10  # παράθυρο (ώρες) για τα στατιστικά ροής της γραμμής
# Στόχος για την πραγματική RUL στον τελευταίο κύκλο κάθε σταθμού (ώστε το demo να έχει διαφορετικές καταστάσεις)
DEFAULT_TARGETS = {"Κοπή": 30, "Συναρμολόγηση": 7, "Έλεγχος": 65, "Συσκευασία": 120}


# ---------------- Δεδομένα και μοντέλο ----------------
@st.cache_resource(show_spinner="Εκπαίδευση του μοντέλου RUL (μία φορά)...")
def load_model():
    train = load_train()
    test, rul_final = load_test()
    features = useful_features(train)
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0)
    model.fit(train[features], train["RUL"])
    test = test.copy()
    test["pred"] = model.predict(test[features])
    test["pred_smooth"] = test.groupby("unit")["pred"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    explainer = shap.TreeExplainer(model)
    lo, hi = train[features].min(), train[features].max()
    return test, rul_final, features, model, explainer, lo, hi


@st.cache_resource(show_spinner=False)
def load_strategy_data():
    """Προβλέψεις RUL εκτός δείγματος για τους 100 κινητήρες εκπαίδευσης (src/make_oof.py)."""
    oof = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "oof_rul.csv")
    life = oof.groupby("unit")["cycle"].max()
    thetas = list(range(5, 61))
    triggers = {th: oof[oof["RUL_smooth"] <= th].groupby("unit")["cycle"].min().reindex(life.index) for th in thetas}
    return life, thetas, triggers


def cost_rate(trigger, life, cost_m, cost_f):
    """Κόστος ανά ώρα λειτουργίας και ποσοστό βλαβών (ίδιος ορισμός με το notebook 03)."""
    trig = trigger.reindex(life.index).to_numpy(dtype=float)
    planned = ~np.isnan(trig) & (trig < life.to_numpy())
    cost = np.where(planned, cost_m, cost_f)
    hours = np.where(planned, trig, life.to_numpy())
    return cost.sum() / hours.sum(), 1 - planned.mean()


def strategy_summary(cost_m, cost_f, theta):
    life, thetas, triggers = load_strategy_data()
    nan = pd.Series(np.nan, index=life.index)
    reactive = cost_rate(nan, life, cost_m, cost_f)
    prev = {k: cost_rate(pd.Series(float(k), index=life.index), life, cost_m, cost_f) for k in range(60, 301, 10)}
    best_k = min(prev, key=lambda k: prev[k][0])
    pred = {th: cost_rate(triggers[th], life, cost_m, cost_f) for th in thetas}
    best_th = min(pred, key=lambda th: pred[th][0])
    ideal = cost_rate(life - 1.0, life, cost_m, cost_f)
    rows = [("Μετά τη βλάβη", reactive), (f"Προληπτική (K = {best_k} ώρες, βέλτιστο)", prev[best_k]),
            (f"Προβλεπτική (θ = {theta}, επιλογή σου)", pred[theta]),
            (f"Προβλεπτική (θ = {best_th}, βέλτιστο)", pred[best_th]), ("Ιδανική (άνω όριο)", ideal)]
    df = pd.DataFrame({
        "Στρατηγική": [r[0] for r in rows],
        "Κόστος (€ ανά ώρα λειτουργίας)": [round(r[1][0], 2) for r in rows],
        "Μείωση σε σχέση με «μετά τη βλάβη»": [f"{1 - r[1][0] / reactive[0]:.0%}" for r in rows],
        "Ποσοστό βλαβών": [f"{r[1][1]:.0%}" for r in rows],
    })
    return df, thetas, [pred[th][0] for th in thetas]


@st.cache_data(show_spinner="Προσομοίωση της γραμμής...")
def line_impact(downtime_h):
    """Επιπλέον προϊόντα-ώρες ανά σταθμό για στάση διάρκειας downtime_h."""
    return {k: v[0] for k, v in extra_all_stations(downtime_h).items()}


def _aggregate(runs, horizon):
    wip = np.mean([r["wip"] for r in runs], axis=0)
    queues = {s: np.mean([r["queues"][s] for r in runs], axis=0) for s in STATIONS}
    fin = np.concatenate([r["finish_t"] for r in runs])
    flow = np.concatenate([r["flow"] for r in runs])
    flow_recent = np.full(horizon + 1, np.nan)
    done_recent = np.zeros(horizon + 1)
    for h in range(horizon + 1):
        m = (fin > h - RECENT_H) & (fin <= h)
        if m.any():
            flow_recent[h] = flow[m].mean()
        done_recent[h] = m.sum() / len(runs) / RECENT_H
    return dict(wip=wip, queues=queues, flow_recent=flow_recent, done_recent=done_recent)


@st.cache_data(show_spinner="Προσομοίωση της γραμμής...")
def line_trajectory(orders, horizon):
    """Η γραμμή με τις εντολές συντήρησης που έχουν δοθεί (μέσος όρος 3 τυχαίων σειρών)."""
    events = [(s, t0, d) for s, t0, d in orders]
    return _aggregate([simulate_line(events, horizon, seed=k) for k in range(3)], horizon)


@st.cache_data(show_spinner=False)
def baseline_trajectory(horizon):
    """Η ίδια γραμμή χωρίς καμία στάση (αναφορά, ίδιοι τυχαίοι αριθμοί)."""
    return _aggregate([simulate_line([], horizon, seed=k) for k in range(3)], horizon)


test, rul_final, features, model, explainer, lo, hi = load_model()

# ---------------- Πλευρική στήλη ----------------
st.sidebar.title("Smart Factory Twin")
all_units = sorted(test["unit"].unique())
lengths = test.groupby("unit")["cycle"].max()

defaults, used = {}, set()
for name, target in DEFAULT_TARGETS.items():
    pool = [u for u in all_units if lengths[u] >= 100 and u not in used]
    pick = 34 if name == "Συναρμολόγηση" else min(pool, key=lambda u: abs(int(rul_final[u]) - target))
    defaults[name] = pick
    used.add(pick)

with st.sidebar.expander("Μηχανή ανά σταθμό", expanded=False):
    assign = {}
    for name in STATIONS:
        assign[name] = st.selectbox(name, all_units, index=all_units.index(defaults[name]), key=f"unit_{name}")

st.sidebar.markdown("### Απόφαση")
theta = st.sidebar.slider("Κατώφλι συντήρησης θ (κύκλοι RUL)", 5, 60, 11,
                          help="Συντήρηση όταν η εξομαλυμένη εκτίμηση RUL πέσει κάτω από το θ.")

st.sidebar.markdown("### Παραδοχές κόστους")
repair_fail = st.sidebar.number_input("Επισκευή βλάβης (€)", 0, 100000, 3000, step=500)
repair_maint = st.sidebar.number_input("Προγραμματισμένη συντήρηση (€)", 0, 100000, 500, step=100)
delay_cost = st.sidebar.number_input("Κόστος καθυστέρησης (€ ανά προϊόν-ώρα)", 0.0, 100.0, 4.0, step=0.5)
down_fail = st.sidebar.slider("Διάρκεια στάσης λόγω βλάβης (ώρες)", 1, 24, 8)
down_maint = st.sidebar.slider("Διάρκεια προγραμματισμένης στάσης (ώρες)", 1, 12, 2)
st.sidebar.caption("Τα κόστη και οι χρόνοι είναι παραδοχές, όχι μετρήσεις.")

# ---------------- Υπολογισμοί που δεν εξαρτώνται από τον χρόνο ----------------
engs = {s: test[test["unit"] == assign[s]].reset_index(drop=True) for s in STATIONS}
last = {s: len(engs[s]) for s in STATIONS}
Tmax = max(last.values())
extra_m, extra_f = line_impact(down_maint), line_impact(down_fail)
cost_m = {s: extra_m[s] * delay_cost + repair_maint for s in STATIONS}
cost_f = {s: extra_f[s] * delay_cost + repair_fail for s in STATIONS}

sig = tuple(assign[s] for s in STATIONS)
if "T" not in st.session_state or st.session_state.get("sig") != sig:
    st.session_state.T = min(int(st.query_params.get("cycle", 30)), Tmax)
    st.session_state.sig = sig
    st.session_state.orders = []
    st.session_state.play = False
    st.session_state.pop("advance", None)
if "orders" not in st.session_state:
    st.session_state.orders = []
if "focus" not in st.session_state:
    qf = st.query_params.get("focus", "Συναρμολόγηση")
    st.session_state.focus = qf if qf in STATIONS else "Συναρμολόγηση"

# ---------------- Κεφαλίδα ----------------
st.title("Smart Factory Twin")
st.caption("Προβλεπτικό και συνταγογραφικό ψηφιακό δίδυμο μιας γραμμής παραγωγής τεσσάρων σταθμών. Κάθε σταθμός έχει "
           "δική του μηχανή. Τα δεδομένα είναι NASA C-MAPSS (προσομοίωση) και αναπαράγονται κύκλο προς κύκλο.")

cfg = dict(assign=assign, engs=engs, last=last, Tmax=Tmax, theta=theta, cost_m=cost_m, cost_f=cost_f,
           extra_m=extra_m, extra_f=extra_f, down_maint=down_maint, down_fail=down_fail,
           repair_maint=repair_maint, repair_fail=repair_fail, delay_cost=delay_cost)


def station_state(s, T, cfg, orders):
    """Κατάσταση σταθμού s τη χρονική στιγμή T. Οι μηχανές ευθυγραμμίζονται ώστε να τελειώνουν μαζί.
    Μετά από εντολή εργασίας ο σταθμός σταματά για τη διάρκεια της συντήρησης και η μηχανή ξαναρχίζει από την αρχή."""
    eng, n = cfg["engs"][s], cfg["last"][s]
    shift = cfg["Tmax"] - n
    mine = [(t0, d) for (st_, t0, d) in orders if st_ == s and t0 <= T]
    maint, restart = False, None
    if mine:
        t0, d = max(mine)
        if T < t0 + d:
            maint, c = True, int(np.clip(t0 - shift, 1, n))  # η μηχανή έχει σταματήσει: δείχνει την τελευταία εκτίμηση
        else:
            restart = t0 + d
            c = int(np.clip(T - restart + 1, 1, n))
    else:
        c = int(np.clip(T - shift, 1, n))
    est = float(eng["pred_smooth"].iloc[c - 1])
    true = min(int(rul_final[cfg["assign"][s]]) + (n - c), RUL_CAP)
    level = "maint" if maint else "alarm" if est <= cfg["theta"] else "warn" if est <= cfg["theta"] + WARN_MARGIN else "ok"
    return dict(station=s, unit=cfg["assign"][s], cycle=c, est=est, true=true, level=level, eng=eng, n=n)


def priority_table(states, cfg):
    rows = []
    for st_ in states.values():
        s = st_["station"]
        saving = cfg["cost_f"][s] - cfg["cost_m"][s]
        rows.append(dict(s=s, st=st_, saving=saving))
    rows.sort(key=lambda r: (LEVEL_RANK[r["st"]["level"]], -r["saving"], r["st"]["est"]))
    return rows


@st.fragment
def live_view(cfg):
    """Το κεντρικό μέρος του dashboard. Ως fragment ανανεώνεται μόνο του κατά την αναπαραγωγή."""
    Tmax, theta = cfg["Tmax"], cfg["theta"]
    # Η προώθηση του χρόνου γίνεται ΠΡΙΝ δημιουργηθούν τα widgets (το Streamlit δεν επιτρέπει αλλαγή μετά)
    if st.session_state.pop("advance", False):
        if st.session_state.T < Tmax:
            st.session_state.T += 1
        else:
            st.session_state.play = False

    c1, c2, c3 = st.columns([4, 2, 2])
    c1.slider("Χρόνος (κύκλοι λειτουργίας)", 1, Tmax, key="T")
    c2.toggle("Αναπαραγωγή «ζωντανά»", key="play")
    speed = c3.select_slider("Ταχύτητα", options=["αργά", "κανονικά", "γρήγορα"], value="κανονικά")

    T = st.session_state.T
    orders = st.session_state.orders
    states = {s: station_state(s, T, cfg, orders) for s in STATIONS}
    ranking = priority_table(states, cfg)
    n_alarm = sum(r["st"]["level"] == "alarm" for r in ranking)
    n_warn = sum(r["st"]["level"] == "warn" for r in ranking)
    in_maint = [r["s"] for r in ranking if r["st"]["level"] == "maint"]

    focus = st.radio("Σταθμός εστίασης (τα νούμερα παρακάτω και οι καρτέλες «Σταθμός εστίασης» και «Γιατί»)", STATIONS, key="focus", horizontal=True)
    fs = states[focus]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Χρόνος", f"{T} / {Tmax}")
    k2.metric("Εκτιμώμενη RUL", f"{fs['est']:.0f} κύκλοι", help=f"Σταθμός εστίασης: {focus}")
    k3.metric("Πραγματική RUL", f"{fs['true']} κύκλοι", help=f"Σταθμός εστίασης: {focus}. Γνωστή μόνο επειδή τα δεδομένα είναι "
              "ιστορικά. Σε πραγματική λειτουργία δεν θα ήταν διαθέσιμη. Έχει άνω όριο 125.")
    k4.metric("Σφάλμα εκτίμησης", f"{fs['est'] - fs['true']:+.0f} κύκλοι")
    k5.metric("Συναγερμοί / προειδοπ.", f"{n_alarm} / {n_warn}")

    first = ranking[0]
    if in_maint:
        st.info(f"Σε συντήρηση τώρα: {', '.join(in_maint)}. Η γραμμή δέχεται την επίπτωση της στάσης (δες την καρτέλα «HMI γραμμής»).")
    if n_alarm:
        names = ", ".join(r["s"] for r in ranking if r["st"]["level"] == "alarm")
        st.error(f"**Σύσταση: προγραμματισμένη συντήρηση τώρα: {names}.** Πρώτα ο σταθμός **{first['s']}**: "
                 f"κόστος συντήρησης {cfg['cost_m'][first['s']]:,.0f} € αντί για {cfg['cost_f'][first['s']]:,.0f} € "
                 f"σε περίπτωση βλάβης (εξοικονόμηση {first['saving']:,.0f} €).".replace(",", "."))
    elif n_warn:
        names = ", ".join(r["s"] for r in ranking if r["st"]["level"] == "warn")
        st.warning(f"**Προειδοποίηση: προγραμματίστε συντήρηση σύντομα: {names}.** Κανένας σταθμός δεν έχει φτάσει "
                   f"ακόμα στο κατώφλι ({theta} κύκλοι).")
    else:
        st.success("**Σύσταση: συνέχιση λειτουργίας.** Όλοι οι σταθμοί είναι πάνω από το κατώφλι προειδοποίησης.")

    tab_hmi, tab_st, tab_shap, tab_prio, tab_cost, tab_about = st.tabs(
        ["HMI γραμμής", "Σταθμός εστίασης", "Γιατί (SHAP)", "Προτεραιότητα και σενάρια", "Κόστος και στρατηγικές", "Σχετικά"])

    # ---------------- HMI γραμμής ----------------
    with tab_hmi:
        sch = go.Figure()
        for i, s in enumerate(STATIONS):
            sd = states[s]
            x0 = 20 + i * 210
            sch.add_shape(type="rect", x0=x0, x1=x0 + 170, y0=30, y1=130, fillcolor=COLORS[sd["level"]],
                          line=dict(color="#111827" if s == focus else COLORS[sd["level"]], width=5 if s == focus else 1),
                          layer="below")
            sch.add_annotation(x=x0 + 85, y=100, text=f"<b>{s}</b>", showarrow=False, font=dict(color="white", size=16))
            sch.add_annotation(x=x0 + 85, y=76, text="σε συντήρηση" if sd["level"] == "maint" else f"RUL {sd['est']:.0f} κύκλοι",
                               showarrow=False, font=dict(color="white", size=14))
            sch.add_annotation(x=x0 + 85, y=52, text=f"κινητήρας {sd['unit']} · {LEVEL_LABEL[sd['level']]}",
                               showarrow=False, font=dict(color="white", size=11))
            if i < 3:
                sch.add_annotation(x=x0 + 210, y=80, ax=x0 + 172, ay=80, xref="x", yref="y", axref="x", ayref="y",
                                   showarrow=True, arrowhead=2, arrowwidth=3, arrowcolor="#9ca3af", text="")
        sch.update_xaxes(visible=False, range=[0, 860])
        sch.update_yaxes(visible=False, range=[15, 150])
        sch.update_layout(height=190, margin=dict(t=10, b=5, l=5, r=5), plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(sch, width="stretch")
        st.caption("Γραμμή παραγωγής: ροή προϊόντων από αριστερά προς τα δεξιά. Το μαύρο περίγραμμα δείχνει τον σταθμό εστίασης.")

        fig = go.Figure()
        for i, s in enumerate(STATIONS):
            sd = states[s]
            fig.add_trace(go.Indicator(
                mode="gauge+number", value=sd["est"], number={"suffix": " κ.", "font": {"size": 28}},
                title={"text": s, "font": {"size": 15}},
                domain={"x": [i / 4 + 0.01, (i + 1) / 4 - 0.01], "y": [0, 1]},
                gauge={"axis": {"range": [0, RUL_CAP]}, "bar": {"color": "#111827"},
                       "steps": [{"range": [0, theta], "color": "#fca5a5"},
                                 {"range": [theta, theta + WARN_MARGIN], "color": "#fde68a"},
                                 {"range": [theta + WARN_MARGIN, RUL_CAP], "color": "#bbf7d0"}],
                       "threshold": {"line": {"color": "#dc2626", "width": 4}, "value": theta}}))
        fig.update_layout(height=230, margin=dict(t=50, b=10, l=20, r=20))
        st.plotly_chart(fig, width="stretch")

        traj = line_trajectory(tuple(orders), Tmax)
        base_t = baseline_trajectory(Tmax)
        st.markdown("**Η γραμμή τώρα** (προσομοίωση SimPy με τις εντολές συντήρησης που έχεις δώσει, σε σύγκριση "
                    "με γραμμή χωρίς στάσεις)")
        q_now = {s_: traj["queues"][s_][T] for s_ in STATIONS}
        worst = max(q_now, key=q_now.get)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Προϊόντα στη γραμμή", f"{traj['wip'][T]:.0f}", f"{traj['wip'][T] - base_t['wip'][T]:+.0f} σε σχέση με χωρίς στάση",
                  delta_color="inverse")
        fr, fb = traj["flow_recent"][T], base_t["flow_recent"][T]
        m2.metric(f"Μέσος χρόνος στη γραμμή ({RECENT_H} ώρες)", "—" if np.isnan(fr) else f"{fr * 60:.0f} λεπτά",
                  None if (np.isnan(fr) or np.isnan(fb)) else f"{(fr - fb) * 60:+.0f} λεπτά", delta_color="inverse")
        m3.metric(f"Παραγωγή ({RECENT_H} ώρες)", f"{traj['done_recent'][T]:.1f} /ώρα",
                  f"{traj['done_recent'][T] - base_t['done_recent'][T]:+.1f}")
        m4.metric("Μεγαλύτερη ουρά", f"{q_now[worst]:.0f} προϊόντα", worst, delta_color="off")
        hrs = np.arange(0, T + 1)
        figw = go.Figure()
        figw.add_trace(go.Scatter(x=hrs, y=base_t["wip"][:T + 1], name="Χωρίς στάσεις", line=dict(color="#9ca3af")))
        figw.add_trace(go.Scatter(x=hrs, y=traj["wip"][:T + 1], name="Με τις εντολές σου", line=dict(color="#2563eb", width=3)))
        for s_, t0, d in orders:
            if t0 <= T:
                figw.add_vrect(x0=t0, x1=t0 + d, fillcolor="#2563eb", opacity=0.15, line_width=0, annotation_text=s_,
                               annotation_position="top left")
        figw.update_layout(title="Προϊόντα που βρίσκονται στη γραμμή (ουρά) ανά ώρα", xaxis_title="Ώρα λειτουργίας",
                           yaxis_title="Προϊόντα στη γραμμή", xaxis_range=[0, Tmax], height=300, margin=dict(t=50, b=30),
                           legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(figw, width="stretch")
        if not orders:
            st.caption("Δώσε μια εντολή συντήρησης στην καρτέλα «Προτεραιότητα και σενάρια» για να δεις την επίπτωσή της εδώ.")

        st.markdown("**Συναγερμοί**")
        shown = False
        for s in STATIONS:
            sd = states[s]
            past = sd["eng"]["pred_smooth"].iloc[:sd["cycle"]]
            hits = [("warn", past[past <= theta + WARN_MARGIN], f"RUL ≤ {theta + WARN_MARGIN}: προγραμματίστε συντήρηση"),
                    ("alarm", past[past <= theta], f"RUL ≤ {theta}: συντήρηση τώρα")]
            for level, hit, msg in hits:
                if not len(hit):
                    continue
                shown = True
                key = f"ack_{s}_{sd['unit']}_{level}"
                acked = st.session_state.get(key, False)
                a, b = st.columns([6, 1])
                a.markdown(f"{'🔴' if level == 'alarm' else '🟡'} **{s}** (κινητήρας {sd['unit']}), κύκλος "
                           f"{int(sd['eng']['cycle'].iloc[hit.index[0]])}: {msg}" + ("  ✅ *επιβεβαιώθηκε*" if acked else ""))
                if not acked and b.button("ACK", key=f"btn_{key}"):
                    st.session_state[key] = True
                    st.rerun(scope="fragment")
        if not shown:
            st.success("Κανένας ενεργός συναγερμός.")

    # ---------------- Σταθμός εστίασης ----------------
    with tab_st:
        a, b = st.columns(2)
        past = fs["eng"].iloc[:fs["cycle"]]
        n = fs["n"]
        true_series = [min(int(rul_final[fs["unit"]]) + (n - c), RUL_CAP) for c in past["cycle"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=past["cycle"], y=true_series, name="Πραγματική RUL", line=dict(color="#6b7280")))
        fig.add_trace(go.Scatter(x=past["cycle"], y=past["pred_smooth"], name="Εκτίμηση (εξομαλυμένη)",
                                 line=dict(color="#2563eb", width=3)))
        fig.add_hline(y=theta, line_dash="dash", line_color="#dc2626", annotation_text="κατώφλι θ")
        fig.update_layout(title=f"{focus} (κινητήρας {fs['unit']}): υπολειπόμενη ωφέλιμη ζωή (RUL)",
                          xaxis_title="Κύκλος του κινητήρα", yaxis_title="RUL (κύκλοι)", xaxis_range=[1, n],
                          yaxis_range=[0, 135], height=380, margin=dict(t=50, b=30), legend=dict(orientation="h", y=-0.2))
        a.plotly_chart(fig, width="stretch")
        chosen = b.multiselect("Αισθητήρες", [f for f in features if f.startswith("s")], default=DEFAULT_SENSORS)
        fig2 = go.Figure()
        for s_ in chosen:
            fig2.add_trace(go.Scatter(x=past["cycle"], y=(past[s_] - lo[s_]) / (hi[s_] - lo[s_] + 1e-9), name=s_))
        fig2.update_layout(title="Αισθητήρες (κανονικοποιημένοι με την περιοχή τιμών της εκπαίδευσης)",
                           xaxis_title="Κύκλος του κινητήρα", yaxis_title="Τιμή (0 έως 1)", xaxis_range=[1, n],
                           height=380, margin=dict(t=50, b=30), legend=dict(orientation="h", y=-0.2))
        b.plotly_chart(fig2, width="stretch")

    # ---------------- Γιατί (SHAP) ----------------
    with tab_shap:
        X_row = fs["eng"][features].iloc[[fs["cycle"] - 1]]
        sv = explainer.shap_values(X_row)[0]
        base = float(np.ravel(explainer.expected_value)[0])
        ser = pd.Series(sv, index=features)
        top = ser.reindex(ser.abs().sort_values(ascending=False).index).head(8)
        fig3 = go.Figure(go.Bar(x=top.values[::-1], y=[f"{f} = {X_row[f].iloc[0]:.2f}" for f in top.index[::-1]],
                                orientation="h", marker_color=["#dc2626" if v < 0 else "#2563eb" for v in top.values[::-1]]))
        fig3.update_layout(title=f"{focus}: πώς προκύπτει η πρόβλεψη του κύκλου {fs['cycle']}: "
                                 f"μέση πρόβλεψη {base:.0f} → {model.predict(X_row)[0]:.0f}",
                           xaxis_title="Συνεισφορά στην πρόβλεψη (κύκλοι)", height=420, margin=dict(t=60, b=30))
        st.plotly_chart(fig3, width="stretch")
        st.caption("Κόκκινο: ο αισθητήρας μειώνει την εκτιμώμενη RUL (δείχνει φθορά). Μπλε: την αυξάνει. "
                   "Οι τιμές SHAP αφορούν την ακατέργαστη πρόβλεψη του τρέχοντος κύκλου, πριν την εξομάλυνση.")

    # ---------------- Προτεραιότητα και σενάρια ----------------
    with tab_prio:
        st.markdown("**Σειρά συντήρησης.** Πρώτα οι σταθμοί σε συναγερμό, μετά σε προειδοποίηση. Μέσα στην ίδια κατάσταση "
                    "προηγείται ο σταθμός όπου μια βλάβη θα κόστιζε περισσότερο στη γραμμή.")
        df = pd.DataFrame([{
            "Σειρά": i + 1, "Σταθμός": r["s"], "Κατάσταση": LEVEL_LABEL[r["st"]["level"]],
            "Εκτιμώμενη RUL": round(r["st"]["est"]), "Κόστος συντήρησης (€)": round(cfg["cost_m"][r["s"]]),
            "Κόστος βλάβης (€)": round(cfg["cost_f"][r["s"]]), "Εξοικονόμηση αν συντηρηθεί (€)": round(r["saving"]),
        } for i, r in enumerate(ranking)])
        st.dataframe(df, hide_index=True, width="stretch")

        st.markdown("**Εντολές εργασίας.** Η εντολή σταματά τον σταθμό για τη διάρκεια της συντήρησης, η γραμμή παίρνει "
                    "την επίπτωση και η μηχανή ξαναρχίζει σαν καινούργια. Η εντολή δεν αποστέλλεται πουθενά, είναι προσομοίωση.")
        cols = st.columns(5)
        for col, s_ in zip(cols[:4], STATIONS):
            sd = states[s_]
            if col.button(f"Εντολή: {s_}", key=f"btn_wo_{s_}", disabled=(sd["level"] in ("ok", "maint"))):
                st.session_state.orders = list(orders) + [(s_, T, cfg["down_maint"])]
                st.rerun(scope="fragment")
            if sd["level"] == "maint":
                col.info("Σε συντήρηση")
        if cols[4].button("Επαναφορά εντολών", key="btn_reset_orders", disabled=not orders):
            st.session_state.orders = []
            st.rerun(scope="fragment")
        if orders:
            st.caption("Εντολές: " + "; ".join(f"{s_} στον χρόνο {t0} ({d} ώρες)" for s_, t0, d in orders))
        st.caption("Τα κουμπιά ενεργοποιούνται μόνο όταν ο σταθμός έχει προειδοποίηση ή συναγερμό. Σε πραγματικό "
                   "εργοστάσιο η εντολή θα έφευγε προς το σύστημα συντήρησης (CMMS).")

        st.markdown("---")
        st.markdown("**Σενάριο «τι θα γίνει αν»:** πόσο κοστίζει στη γραμμή μια βλάβη, ανάλογα με τον σταθμό και τη διάρκεια.")
        scn_h = st.slider("Διάρκεια στάσης (ώρες)", 1, 24, cfg["down_fail"], key="scn_hours")
        scn = line_impact(scn_h)
        scn_df = pd.DataFrame({
            "Σταθμός": STATIONS,
            "Επιπλέον προϊόντα-ώρες": [round(scn[s], 1) for s in STATIONS],
            "Κόστος καθυστέρησης (€)": [round(scn[s] * cfg["delay_cost"]) for s in STATIONS],
            "Κόστος επισκευής (€)": [cfg["repair_fail"]] * 4,
            "Συνολικό κόστος βλάβης (€)": [round(scn[s] * cfg["delay_cost"] + cfg["repair_fail"]) for s in STATIONS],
        })
        st.dataframe(scn_df, hide_index=True, width="stretch")
        figb = go.Figure(go.Bar(x=STATIONS, y=scn_df["Συνολικό κόστος βλάβης (€)"], marker_color="#dc2626"))
        figb.update_layout(title=f"Κόστος μιας βλάβης {scn_h} ωρών ανά σταθμό", yaxis_title="€", height=300,
                           margin=dict(t=50, b=30))
        st.plotly_chart(figb, width="stretch")
        st.caption("Οι σταθμοί πριν από το στενό σημείο (κοπή) και το ίδιο το στενό σημείο (συναρμολόγηση) κοστίζουν "
                   "πολύ περισσότερο από όσους βρίσκονται μετά (έλεγχος, συσκευασία): μια στάση δημιουργεί ουρά που "
                   "χρειάζεται πολλή ώρα για να αδειάσει.")

    # ---------------- Κόστος και στρατηγικές ----------------
    with tab_cost:
        cm, cf = cfg["cost_m"][focus], cfg["cost_f"][focus]
        st.markdown(f"**Γεγονότα στον σταθμό {focus}** (προσομοίωση SimPy, 20 επαναλήψεις)")
        ev = pd.DataFrame({
            "Ενέργεια": ["Προγραμματισμένη συντήρηση", "Απρογραμμάτιστη βλάβη"],
            "Διάρκεια στάσης (ώρες)": [cfg["down_maint"], cfg["down_fail"]],
            "Επιπλέον προϊόντα-ώρες στη γραμμή": [round(cfg["extra_m"][focus], 1), round(cfg["extra_f"][focus], 1)],
            "Κόστος καθυστέρησης (€)": [round(cfg["extra_m"][focus] * cfg["delay_cost"]),
                                        round(cfg["extra_f"][focus] * cfg["delay_cost"])],
            "Κόστος επισκευής (€)": [cfg["repair_maint"], cfg["repair_fail"]],
            "Συνολικό κόστος (€)": [round(cm), round(cf)],
        })
        st.dataframe(ev, hide_index=True, width="stretch")
        st.markdown(f"**Σύγκριση στρατηγικών συντήρησης για τον σταθμό {focus}** (ενημερώνεται με τα κόστη, τις "
                    f"διάρκειες στάσης και το θ της πλευρικής στήλης)")
        summary, thetas, theta_costs = strategy_summary(cm, cf, theta)
        st.dataframe(summary, hide_index=True, width="stretch")
        fig5 = go.Figure(go.Scatter(x=thetas, y=theta_costs, mode="lines", line=dict(color="#2563eb", width=3)))
        fig5.add_vline(x=theta, line_dash="dash", line_color="#dc2626", annotation_text="το θ σου")
        fig5.update_layout(title="Κόστος της προβλεπτικής στρατηγικής ανάλογα με το κατώφλι θ",
                           xaxis_title="Κατώφλι θ (κύκλοι RUL)", yaxis_title="€ ανά ώρα λειτουργίας",
                           height=320, margin=dict(t=50, b=30))
        st.plotly_chart(fig5, width="stretch")
        st.caption("Μικρό θ: η συντήρηση γίνεται αργά και κάποιες μηχανές χαλούν πριν. Μεγάλο θ: συντηρούμε πολύ νωρίς "
                   "και χάνουμε ωφέλιμη ζωή. Τα νούμερα προκύπτουν από τις προβλέψεις εκτός δείγματος των 100 κινητήρων "
                   "εκπαίδευσης (notebook 03).")

    # ---------------- Σχετικά ----------------
    with tab_about:
        st.markdown("""
**Τι είναι αυτό το twin.** Ένα εικονικό αντίγραφο μιας γραμμής παραγωγής τεσσάρων σταθμών. Κάθε σταθμός έχει δική του
μηχανή και σε κάθε κύκλο το twin δέχεται μετρήσεις, ενημερώνει την εκτίμηση για την κατάσταση της μηχανής, προσομοιώνει
τις συνέπειες μιας στάσης στη γραμμή και προτείνει σειρά συντήρησης.

| Συνιστώσα | Τι κάνει |
|---|---|
| Μοντέλο μηχανής | Random forest εκτιμά την RUL κάθε σταθμού από τους αισθητήρες (notebooks 01 και 04) |
| Μοντέλο διεργασίας | Προσομοίωση SimPy της γραμμής 4 σταθμών (notebooks 02 και 03) |
| Απόφαση | Συντήρηση όταν η εκτίμηση πέσει κάτω από το θ, σειρά ανά κόστος βλάβης (notebook 03) |
| Εξήγηση | Τιμές SHAP (notebook 05) |
| Επιστροφή της απόφασης | Η εντολή εργασίας σταματά τον σταθμό στην προσομοίωση, η γραμμή παίρνει την επίπτωση και η μηχανή ξαναρχίζει |

**Περιορισμοί.**
- Η επιστροφή της απόφασης γίνεται **μέσα στην προσομοίωση**: δεν υπάρχει φυσικό σύστημα να δεχτεί την εντολή.
- Δεν υπάρχει πραγματική γραμμή. Τα δεδομένα NASA C-MAPSS είναι προσομοίωση κινητήρων και **κάθε σταθμός παίρνει έναν
  κινητήρα ως αντιπρόσωπο της μηχανής του**: είναι παραδοχή μοντελοποίησης. Η «ζωντανή» ροή είναι αναπαραγωγή.
  Η απόφαση δεν επιστρέφει σε φυσικό σύστημα.
- Τα κόστη, οι χρόνοι επεξεργασίας, οι διάρκειες στάσης και το κόστος επισκευής (ίδιο για όλους τους σταθμούς) είναι παραδοχές.
- Οι μηχανές ευθυγραμμίζονται ώστε να τελειώνουν την ίδια χρονική στιγμή· οι πιο σύντομες ξεκινούν «μετά» (μένουν στον πρώτο κύκλο).
- Το dashboard χρησιμοποιεί το random forest. Το LSTM του notebook 04 είναι ακριβέστερο στην εκτίμηση, αλλά στο
  κόστος συντήρησης δεν έδωσε ουσιαστική διαφορά.
- Η πραγματική RUL φαίνεται μόνο επειδή τα δεδομένα είναι ιστορικά.
""")

    if st.session_state.play:
        time.sleep({"αργά": 0.6, "κανονικά": 0.25, "γρήγορα": 0.05}[speed])
        st.session_state.advance = True
        st.rerun(scope="fragment")


live_view(cfg)
