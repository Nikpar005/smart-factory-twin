"""Smart Factory Twin: dashboard του ψηφιακού διδύμου μιας γραμμής παραγωγής.

Κάθε σταθμός της γραμμής έχει τον δικό του κινητήρα (δεδομένα NASA C-MAPSS που αναπαράγονται κύκλο προς κύκλο).
Σε κάθε κύκλο το twin εκτιμά την RUL κάθε σταθμού, προσομοιώνει την επίπτωση μιας στάσης στη γραμμή (SimPy),
προτείνει σειρά συντήρησης και εξηγεί την εκτίμηση (SHAP).
"""
import base64
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from streamlit.errors import StreamlitAPIException
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import RUL_CAP, load_test, load_train, useful_features  # noqa: E402
from line_sim import STATIONS, extra_all_stations, simulate_line  # noqa: E402

st.set_page_config(page_title="Smart Factory Twin", page_icon="🏭", layout="wide")

DEFAULT_SENSORS = ["s11", "s4", "s12", "s7", "s9"]
WARN_MARGIN = 20  # η προειδοποίηση ξεκινά WARN_MARGIN κύκλους πάνω από το κατώφλι θ
SENSOR_COLORS = ["#3B82F6", "#22D3EE", "#A78BFA", "#94A3B8", "#E2E8F0"]  # χωρίς πράσινο, κεχριμπαρί, κόκκινο
LEVEL_RANK = {"alarm": 0, "warn": 1, "ok": 2, "maint": 3, "fail": 3}
LEVEL_LABEL = {"alarm": "Συναγερμός", "warn": "Προειδοποίηση", "ok": "Κανονικά", "maint": "Σε συντήρηση", "fail": "Βλάβη · επισκευή"}
DOWN = ("maint", "fail")  # καταστάσεις όπου ο σταθμός είναι εκτός λειτουργίας
DEMO_START = 192  # κύκλος εκκίνησης του σεναρίου DEMO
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
    events = [(s, t0, d) for s, t0, d, _kind in orders]
    return _aggregate([simulate_line(events, horizon, seed=k) for k in range(3)], horizon)


@st.cache_data(show_spinner=False)
def baseline_trajectory(horizon):
    """Η ίδια γραμμή χωρίς καμία στάση (αναφορά, ίδιοι τυχαίοι αριθμοί)."""
    return _aggregate([simulate_line([], horizon, seed=k) for k in range(3)], horizon)


def order_cost(order, delay_cost, repair_maint, repair_fail):
    """Κόστος ενός συμβάντος: επιπλέον προϊόντα-ώρες × κόστος καθυστέρησης + κόστος επισκευής."""
    s, _t0, d, kind = order
    return line_impact(d)[s] * delay_cost + (repair_fail if kind == "fail" else repair_maint)


def eur(x):
    return f"{x:,.0f}".replace(",", ".")


test, rul_final, features, model, explainer, lo, hi = load_model()

# ---------------- Εμφάνιση (θέμα βιομηχανικού HMI) ----------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--bg:#0B1018;--panel:#131B26;--panel2:#18222F;--line:#243041;--text:#E6EAF0;--muted:#8A97A8;--primary:#3B82F6;
--ok:#22C55E;--warn:#F59E0B;--alarm:#EF4444;--maint:#22D3EE;}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg)!important;font-family:'Inter',system-ui,sans-serif!important;color:var(--text)}
.block-container{padding:1.1rem 1.6rem 3rem!important;max-width:1560px}
[data-testid="stSidebar"]{background:var(--panel)!important;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid var(--line);border-radius:6px;background:var(--bg)}
[data-testid="stSidebar"] [data-testid="stExpander"] summary{font-size:13px;font-weight:600;letter-spacing:.02em}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3{font-family:'Inter',sans-serif!important;letter-spacing:0!important}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:2px;border-bottom:1px solid var(--line)}
[data-testid="stTabs"] button[data-baseweb="tab"]{font-size:13px;font-weight:500;color:var(--muted);padding:8px 14px}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--text)}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:var(--primary)!important;height:2px}
.stHtml:has(> style), .stHtml:has(style){height:0;margin:0;padding:0}
.topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;padding-bottom:10px;border-bottom:1px solid var(--line);margin-bottom:12px}
.brand{font-size:19px;font-weight:600;letter-spacing:.01em}
.brand-sub{font-size:12px;color:var(--muted);margin-top:2px}
.chips{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.chip{font-size:11px;font-weight:500;color:#B6C2D2;border:1px solid var(--line);background:var(--panel);padding:4px 9px;border-radius:4px;white-space:nowrap}
.chip-sim{color:#9CC1FF;border-color:#2B4C86;background:#10223F}
.chip-off{color:var(--muted)}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:6px 0 12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--line);border-radius:6px;padding:10px 14px 11px;min-width:0}
.kpi-ok{border-left-color:var(--ok)}.kpi-warn{border-left-color:var(--warn)}.kpi-alarm{border-left-color:var(--alarm)}.kpi-maint{border-left-color:var(--maint)}.kpi-fail{border-left-color:var(--alarm)}.kpi-info{border-left-color:var(--primary)}
.kl{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);line-height:1.25}
.kv{font-family:'IBM Plex Mono',ui-monospace,monospace;font-size:26px;font-weight:600;line-height:1.25;margin-top:4px;white-space:nowrap}
.kv.kt{font-family:'Inter',sans-serif;font-size:20px}
.ku{font-family:'Inter',sans-serif;font-size:12px;font-weight:500;color:var(--muted);margin-left:6px}
.ks{font-size:12px;color:var(--muted);margin-top:2px;line-height:1.35}
.callout{border:1px solid var(--line);border-left:4px solid var(--muted);background:var(--panel);border-radius:6px;padding:10px 14px;margin:2px 0 12px;font-size:14px;line-height:1.45}
.callout b{font-weight:600}
.co-ok{border-left-color:var(--ok)}.co-warn{border-left-color:var(--warn)}.co-alarm{border-left-color:var(--alarm)}.co-maint{border-left-color:var(--maint)}.co-fail{border-left-color:var(--alarm)}.co-info{border-left-color:var(--primary)}
.sec{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin:14px 0 8px}
.line{display:flex;align-items:stretch;margin:4px 0 10px}
.mach{flex:1 1 0;min-width:0;background:var(--panel);border:1px solid var(--line);border-top:3px solid var(--muted);border-radius:6px;padding:12px 14px}
.mach.focus{outline:1px solid var(--primary);outline-offset:1px}
.m-ok{border-top-color:var(--ok)}.m-warn{border-top-color:var(--warn)}.m-alarm{border-top-color:var(--alarm)}.m-maint{border-top-color:var(--maint)}.m-fail{border-top-color:var(--alarm)}
.mh{display:flex;align-items:center;gap:9px}
.mh img{width:26px;height:26px;flex:0 0 26px}
.mn{font-size:14px;font-weight:600;line-height:1.2}
.mid{font-size:11px;color:var(--muted)}
.st{margin-left:auto;display:flex;align-items:center;gap:6px;font-size:10.5px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;white-space:nowrap}
.dot{width:8px;height:8px;border-radius:50%;background:var(--muted);display:inline-block}
.d-ok{background:var(--ok)}.d-warn{background:var(--warn)}.d-alarm{background:var(--alarm);animation:blink 1.4s steps(2,start) infinite}.d-maint{background:var(--maint)}.d-fail{background:var(--alarm)}
.t-ok{color:var(--ok)}.t-warn{color:var(--warn)}.t-alarm{color:var(--alarm)}.t-maint{color:var(--maint)}.t-fail{color:var(--alarm)}
@keyframes blink{to{visibility:hidden}}
.rul{margin-top:12px;display:flex;align-items:baseline;gap:6px;flex-wrap:wrap}
.rul .st{align-self:center}
.rul .n{font-family:'IBM Plex Mono',monospace;font-size:30px;font-weight:600;line-height:1}
.rul .u{font-size:12px;color:var(--muted)}
.bar{position:relative;height:8px;background:#0B1018;border:1px solid var(--line);border-radius:2px;margin-top:10px}
.bar>i{position:absolute;left:0;top:0;bottom:0;border-radius:1px;display:block}
.bar>b{position:absolute;top:-4px;bottom:-4px;width:1px;background:#C9D3E0;opacity:.7}
.bf-ok{background:var(--ok)}.bf-warn{background:var(--warn)}.bf-alarm{background:var(--alarm)}.bf-maint{background:var(--maint)}.bf-fail{background:var(--alarm)}
.bl{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:10px;color:var(--muted);margin-top:4px}
.mf{font-size:11px;color:var(--muted);margin-top:8px;display:flex;justify-content:space-between;gap:8px}
.conn{flex:0 0 34px;position:relative}
.conn::before{content:"";position:absolute;left:3px;right:10px;top:50%;height:2px;background:#3A4A60;margin-top:-1px}
.conn::after{content:"";position:absolute;right:3px;top:50%;margin-top:-5px;border-left:7px solid #3A4A60;border-top:5px solid transparent;border-bottom:5px solid transparent}
@media(max-width:900px){.block-container{padding-top:3.4rem!important}.line{flex-direction:column}.conn{flex:0 0 30px;width:34px;align-self:center;transform:rotate(90deg)}.kv{font-size:22px}}
.al-h,.al-c{font-size:12.5px;padding:7px 4px;line-height:1.35}
.al-h{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);border-bottom:1px solid var(--line)}
.al-c{border-bottom:1px solid #1B2634}
.al-m{font-family:'IBM Plex Mono',monospace}
.sev{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:600;letter-spacing:.04em}
.ackd{color:var(--muted);font-size:11px}
.sbnote{font-size:11.5px;color:var(--muted);line-height:1.45;border:1px solid var(--line);border-radius:6px;background:var(--bg);padding:8px 10px;margin:6px 0 10px}
[data-testid="stRadio"] label p{font-size:13px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:6px}
.stButton button{border-radius:4px;font-size:12.5px;font-weight:500}
</style>
"""
KIOSK_CSS = """<style>
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stToolbar"]{display:none!important}
.block-container{padding-top:.6rem!important;max-width:none!important}
</style>"""

ICONS = {  # εικονίδια γραμμής 24x24 (SVG ως εικόνα δεδομένων)
    "Κοπή": '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="2"/><path d="M12 2.5v3M21.5 12h-3M12 21.5v-3M2.5 12h3M5.3 5.3l2 2M18.7 5.3l-2 2M18.7 18.7l-2-2M5.3 18.7l2-2"/>',
    "Συναρμολόγηση": '<path d="M4 21h9M8.5 21v-6l5.5-6.5 4.5 3.5"/><circle cx="8.5" cy="15" r="1.4"/><circle cx="14" cy="8.5" r="1.4"/><path d="M18.5 12l2.2-2M18.5 12l2.2 2.2"/>',
    "Έλεγχος": '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5.5 5.5"/><path d="M7.8 10.6l2 2 3.2-3.8"/>',
    "Συσκευασία": '<path d="M3 7.5l9-4 9 4v9l-9 4-9-4z"/><path d="M3 7.5l9 4 9-4M12 11.5v9"/>',
}


def icon_uri(name):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#9FB0C5" '
           f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def kpi(label, value, unit="", sub="", level="", text=False):
    cls = f" kpi-{level}" if level else ""
    vcls = "kv kt" if text else "kv"
    u = f'<span class="ku">{unit}</span>' if unit else ""
    s = f'<div class="ks">{sub}</div>' if sub else ""
    return f'<div class="kpi{cls}"><div class="kl">{label}</div><div class="{vcls}">{value}{u}</div>{s}</div>'


def kpi_row(items):
    st.html('<div class="kpi-grid">' + "".join(items) + "</div>")


def callout(level, text):
    st.html(f'<div class="callout co-{level}">{text}</div>')


def section(text):
    st.html(f'<div class="sec">{text}</div>')


def style_fig(fig, height=320):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#131B26", plot_bgcolor="#131B26", height=height,
                      font=dict(family="Inter, sans-serif", color="#C9D3E0", size=12),
                      title=dict(font=dict(size=14, color="#E6EAF0"), x=0.01), margin=dict(t=44, b=34, l=52, r=18),
                      legend=dict(orientation="h", y=-0.22, font=dict(size=11)))
    fig.update_xaxes(gridcolor="#1F2A3A", zeroline=False, linecolor="#243041", tickfont=dict(family="IBM Plex Mono, monospace", size=11))
    fig.update_yaxes(gridcolor="#1F2A3A", zeroline=False, linecolor="#243041", tickfont=dict(family="IBM Plex Mono, monospace", size=11))
    return fig


def show(fig, height=320):
    st.plotly_chart(style_fig(fig, height), width="stretch", theme=None)


# ---------------- Πλευρική στήλη ----------------
if "kiosk" not in st.session_state:
    st.session_state.kiosk = st.query_params.get("kiosk") == "1"
kiosk = st.session_state.kiosk
st.html(CSS + (KIOSK_CSS if kiosk else ""))

st.sidebar.markdown("#### Smart Factory Twin")
st.sidebar.html('<div class="sbnote"><b>Κατάσταση: προσομοίωση.</b> Δεν υπάρχει σύνδεση με φυσικές μηχανές. '
                'Τα δεδομένα είναι αναπαραγωγή NASA C-MAPSS και οι εντολές συντήρησης προσομοιώνονται.</div>')
all_units = sorted(test["unit"].unique())
lengths = test.groupby("unit")["cycle"].max()

defaults, used = {}, set()
for name, target in DEFAULT_TARGETS.items():
    pool = [u for u in all_units if lengths[u] >= 100 and u not in used]
    pick = 34 if name == "Συναρμολόγηση" else min(pool, key=lambda u: abs(int(rul_final[u]) - target))
    defaults[name] = pick
    used.add(pick)

st.session_state["_defaults"] = defaults
with st.sidebar.expander("Μηχανή ανά σταθμό", expanded=False):
    assign = {}
    for name in STATIONS:
        assign[name] = st.selectbox(name, all_units, index=all_units.index(defaults[name]), key=f"unit_{name}")

with st.sidebar.expander("Κατώφλι συντήρησης", expanded=True):
    theta = st.slider("Κατώφλι θ (κύκλοι RUL)", 5, 60, 11,
                      help="Συντήρηση όταν η εξομαλυμένη εκτίμηση RUL πέσει κάτω από το θ.")

with st.sidebar.expander("Παραδοχές κόστους", expanded=False):
    repair_fail = st.number_input("Επισκευή βλάβης (€)", 0, 100000, 3000, step=500)
    repair_maint = st.number_input("Προγραμματισμένη συντήρηση (€)", 0, 100000, 500, step=100)
    delay_cost = st.number_input("Κόστος καθυστέρησης (€ ανά προϊόν-ώρα)", 0.0, 100.0, 4.0, step=0.5)
    down_fail = st.slider("Διάρκεια στάσης λόγω βλάβης (ώρες)", 1, 24, 8)
    down_maint = st.slider("Διάρκεια προγραμματισμένης στάσης (ώρες)", 1, 12, 2)
    st.caption("Τα κόστη και οι χρόνοι είναι παραδοχές, όχι μετρήσεις.")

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
st.session_state.orders = [tuple(o) + ("maint",) if len(o) == 3 else tuple(o) for o in st.session_state.orders]
st.session_state.setdefault("speed", "κανονικά")
st.session_state.setdefault("demo", None)
if "focus" not in st.session_state:
    qf = st.query_params.get("focus", "Συναρμολόγηση")
    st.session_state.focus = qf if qf in STATIONS else "Συναρμολόγηση"

# ---------------- Κεφαλίδα ----------------


def start_demo():
    """Σενάριο παρουσίασης: επαναφορά στις προεπιλεγμένες μηχανές και αυτόματη αναπαραγωγή."""
    d = st.session_state.get("_defaults")
    if d:
        for name, u in d.items():
            st.session_state[f"unit_{name}"] = u
        st.session_state.sig = tuple(d[s] for s in STATIONS)
    st.session_state.T = DEMO_START
    st.session_state.orders = []
    st.session_state.play = True
    st.session_state.speed = "κανονικά"
    st.session_state.focus = "Συναρμολόγηση"
    st.session_state.pop("advance", None)
    st.session_state.demo = dict(step=0, t=0)


def stop_demo():
    st.session_state.demo = None
    st.session_state.play = False


h1, hb, h2 = st.columns([5, 1.5, 2], vertical_alignment="center")
h1.html('<div class="topbar" style="border:0;margin:0;padding:0"><div><div class="brand">Smart Factory Twin</div>'
        '<div class="brand-sub">Παρακολούθηση γραμμής παραγωγής και προβλεπτική συντήρηση</div></div>'
        '<div class="chips"><span class="chip chip-sim">● ΠΡΟΣΟΜΟΙΩΣΗ</span>'
        '<span class="chip">Πηγή δεδομένων: αναπαραγωγή NASA C-MAPSS</span>'
        '<span class="chip chip-off">○ Σύνδεση με φυσικές μηχανές: καμία</span>'
        '<span class="chip">Εντολές: προσομοιωμένες</span></div></div>')
if st.session_state.demo:
    hb.button("■ Τέλος DEMO", key="btn_demo_stop", on_click=stop_demo, width="stretch")
else:
    hb.button("▶ DEMO", key="btn_demo", on_click=start_demo, type="primary", width="stretch",
              help="Αυτόματο σενάριο παρουσίασης: κανονική λειτουργία, προειδοποίηση, εντολή συντήρησης, επανεκκίνηση και μια τυχαία βλάβη για σύγκριση.")
h2.toggle("Πλήρης οθόνη HMI", key="kiosk", help="Κρύβει την πλευρική στήλη και δείχνει μόνο την οθόνη του χειριστή. "
          "Για πλήρη οθόνη του browser πάτα F11.")
st.html('<div style="border-bottom:1px solid #243041;margin:6px 0 10px"></div>')

cfg = dict(assign=assign, engs=engs, last=last, Tmax=Tmax, theta=theta, cost_m=cost_m, cost_f=cost_f,
           extra_m=extra_m, extra_f=extra_f, down_maint=down_maint, down_fail=down_fail,
           repair_maint=repair_maint, repair_fail=repair_fail, delay_cost=delay_cost, kiosk=kiosk)


def station_state(s, T, cfg, orders):
    """Κατάσταση σταθμού s τη χρονική στιγμή T. Οι μηχανές ευθυγραμμίζονται ώστε να τελειώνουν μαζί.
    Μετά από εντολή εργασίας ο σταθμός σταματά για τη διάρκεια της συντήρησης και η μηχανή ξαναρχίζει από την αρχή."""
    eng, n = cfg["engs"][s], cfg["last"][s]
    shift = cfg["Tmax"] - n
    mine = [(t0, d, k) for (st_, t0, d, k) in orders if st_ == s and t0 <= T]
    down = None
    if mine:
        t0, d, kind = max(mine)
        if T < t0 + d:
            down, c = kind, int(np.clip(t0 - shift, 1, n))  # η μηχανή έχει σταματήσει: δείχνει την τελευταία εκτίμηση
        else:
            c = int(np.clip(T - (t0 + d) + 1, 1, n))
    else:
        c = int(np.clip(T - shift, 1, n))
    est = float(eng["pred_smooth"].iloc[c - 1])
    true = min(int(rul_final[cfg["assign"][s]]) + (n - c), RUL_CAP)
    level = down if down else "alarm" if est <= cfg["theta"] else "warn" if est <= cfg["theta"] + WARN_MARGIN else "ok"
    return dict(station=s, unit=cfg["assign"][s], cycle=c, est=est, true=true, level=level, eng=eng, n=n)


def priority_table(states, cfg):
    rows = []
    for st_ in states.values():
        s = st_["station"]
        rows.append(dict(s=s, st=st_, saving=cfg["cost_f"][s] - cfg["cost_m"][s]))
    rows.sort(key=lambda r: (LEVEL_RANK[r["st"]["level"]], -r["saving"], r["st"]["est"]))
    return rows


def machine_card(sd, theta, focus):
    lv = sd["level"]
    maint = lv in DOWN
    pct = 0 if maint else max(0.0, min(100.0, sd["est"] / RUL_CAP * 100))
    rul = "—" if maint else f"{sd['est']:.0f}"
    foc = " focus" if sd["station"] == focus else ""
    return (f'<div class="mach m-{lv}{foc}"><div class="mh"><img src="{icon_uri(sd["station"])}" alt="">'
            f'<div><div class="mn">{sd["station"]}</div><div class="mid">Κινητήρας {sd["unit"]}</div></div>'
            f'</div>'
            f'<div class="rul"><span class="n">{rul}</span><span class="u">κύκλοι RUL</span>'
            f'<div class="st t-{lv}"><span class="dot d-{lv}"></span>{LEVEL_LABEL[lv]}</div></div>'
            f'<div class="bar"><i class="bf-{lv}" style="width:{pct:.1f}%"></i>'
            f'<b style="left:{theta / RUL_CAP * 100:.1f}%"></b><b style="left:{(theta + WARN_MARGIN) / RUL_CAP * 100:.1f}%"></b></div>'
            f'<div class="bl"><span>0</span><span>θ {theta}</span><span>{theta + WARN_MARGIN}</span><span>{RUL_CAP}</span></div>'
            f'<div class="mf"><span>Κύκλος {sd["cycle"]} / {sd["n"]}</span>'
            f'<span>Πραγματική RUL {sd["true"]}</span></div></div>')


def line_view(states):
    parts = []
    for i, s in enumerate(STATIONS):
        parts.append(machine_card(states[s], cfg["theta"], st.session_state.focus))
        if i < 3:
            parts.append('<div class="conn"></div>')
    st.html('<div class="line">' + "".join(parts) + "</div>")


def run_demo(T, states, cfg):
    """Σενάριο DEMO: ελέγχει σε κάθε κύκλο σε ποιο βήμα βρίσκεται η παρουσίαση, δίνει μόνο του τις εντολές
    και επιστρέφει (έδωσε_εντολή, κείμενο_αφήγησης). Οι εντολές περνούν από τον ίδιο μηχανισμό με τα κουμπιά."""
    d = st.session_state.demo
    asm, orders, changed = states["Συναρμολόγηση"], st.session_state.orders, False
    if d["step"] < 5 and T >= cfg["Tmax"]:
        d["step"] = 5
    if d["step"] == 0 and asm["level"] in ("warn", "alarm"):
        d["step"], d["t"] = 1, T
    elif d["step"] == 1 and T >= d["t"] + 2:
        if asm["level"] not in DOWN:
            st.session_state.orders = orders = list(orders) + [("Συναρμολόγηση", T, cfg["down_maint"], "maint")]
            changed = True
        d["step"], d["t"] = 2, T
    elif d["step"] == 2 and not changed and asm["level"] not in DOWN:
        d["step"], d["t"] = 3, T
    elif d["step"] == 3 and T >= d["t"] + 1:
        st.session_state.orders = list(orders) + [("Κοπή", T, cfg["down_fail"], "fail")]
        changed = True
        d["step"], d["t"] = 4, T
    cm, cf = cfg["cost_m"]["Κοπή"], cfg["cost_f"]["Κοπή"]
    notes = {
        0: "<b>DEMO 1/5 · Κανονική λειτουργία.</b> Το twin διαβάζει τους αισθητήρες κάθε μηχανής και εκτιμά πόσους κύκλους ζωής "
           "απομένουν (RUL). Όλοι οι σταθμοί είναι ακόμα πράσινοι.",
        1: f"<b>DEMO 2/5 · Προειδοποίηση στη Συναρμολόγηση.</b> Η εκτιμώμενη RUL έπεσε κάτω από {cfg['theta'] + WARN_MARGIN} κύκλους. "
           "Η μηχανή δεν έχει χαλάσει, αλλά το twin προτείνει προγραμματισμένη συντήρηση. Είναι το στενό σημείο της γραμμής.",
        2: f"<b>DEMO 3/5 · Εντολή συντήρησης (προσομοιωμένη).</b> Ο σταθμός σταμάτησε {cfg['down_maint']} ώρες. "
           "Δες στην «Η γραμμή τώρα» την ουρά να ανεβαίνει και το κόστος του συμβάντος.",
        3: "<b>DEMO 4/5 · Η μηχανή ξαναρχίζει σαν καινούργια.</b> Η RUL γύρισε ψηλά και η γραμμή αδειάζει σιγά σιγά την ουρά.",
        4: f"<b>DEMO 5/5 · Για σύγκριση: τυχαία βλάβη στην Κοπή, χωρίς προειδοποίηση.</b> Στάση {cfg['down_fail']} ωρών. "
           f"Για την Κοπή μια προγραμματισμένη συντήρηση θα κόστιζε {eur(cm)} € και η βλάβη {eur(cf)} €.",
        5: f"<b>DEMO · Τέλος.</b> Συμπέρασμα: με προειδοποίηση η συντήρηση γίνεται όταν θέλουμε και κοστίζει λιγότερο "
           f"(Κοπή: {eur(cm)} € αντί για {eur(cf)} €). Πάτα «Τέλος DEMO» ή ξανά DEMO για επανάληψη.",
    }
    return changed, notes[d["step"]]


@st.fragment
def live_view(cfg):
    """Το κεντρικό μέρος του dashboard. Ως fragment ανανεώνεται μόνο του κατά την αναπαραγωγή."""
    Tmax, theta, kiosk = cfg["Tmax"], cfg["theta"], cfg["kiosk"]
    # Η προώθηση του χρόνου γίνεται ΠΡΙΝ δημιουργηθούν τα widgets (το Streamlit δεν επιτρέπει αλλαγή μετά)
    if st.session_state.pop("advance", False):
        if st.session_state.T < Tmax:
            st.session_state.T += 1
        else:
            st.session_state.play = False

    c1, c2, c3 = st.columns([4, 2, 2], vertical_alignment="bottom")
    c1.slider("Χρόνος (κύκλοι λειτουργίας)", 1, Tmax, key="T")
    c2.toggle("Αναπαραγωγή «ζωντανά»", key="play")
    speed = c3.select_slider("Ταχύτητα", options=["αργά", "κανονικά", "γρήγορα"], key="speed")

    T = st.session_state.T
    orders = st.session_state.orders
    states = {s: station_state(s, T, cfg, orders) for s in STATIONS}
    demo_note = None
    if st.session_state.demo:
        changed, demo_note = run_demo(T, states, cfg)
        if changed:
            orders = st.session_state.orders
            states = {s: station_state(s, T, cfg, orders) for s in STATIONS}
    ranking = priority_table(states, cfg)
    n_alarm = sum(r["st"]["level"] == "alarm" for r in ranking)
    n_warn = sum(r["st"]["level"] == "warn" for r in ranking)
    in_maint = [r["s"] for r in ranking if r["st"]["level"] == "maint"]
    in_fail = [r["s"] for r in ranking if r["st"]["level"] == "fail"]

    if not kiosk:
        st.radio("Σταθμός εστίασης (για τα στοιχεία παρακάτω και τις καρτέλες «Σταθμός εστίασης» και «Γιατί»)",
                 STATIONS, key="focus", horizontal=True)
    focus = st.session_state.focus
    fs = states[focus]

    kpi_row([
        kpi("Χρόνος λειτουργίας", f"{T}", f"/ {Tmax} κύκλοι", level="info"),
        kpi(f"Εκτιμώμενη RUL · {focus}", "—" if fs["level"] in DOWN else f"{fs['est']:.0f}", "κύκλοι",
            LEVEL_LABEL[fs["level"]], level=fs["level"]),
        kpi(f"Πραγματική RUL · {focus}", f"{fs['true']}", "κύκλοι",
            "Γνωστή μόνο επειδή τα δεδομένα είναι ιστορικά (άνω όριο 125)"),
        kpi("Σφάλμα εκτίμησης", f"{fs['est'] - fs['true']:+.0f}", "κύκλοι", "εκτίμηση − πραγματική"),
        kpi("Συναγερμοί", f"{n_alarm}", "", f"{n_warn} προειδοποιήσεις · {len(in_maint) + len(in_fail)} εκτός λειτουργίας",
            level="alarm" if n_alarm else "warn" if n_warn else "ok"),
    ])

    first = ranking[0]
    if demo_note:
        callout("info", demo_note)
    if in_fail:
        callout("fail", f"<b>Βλάβη τώρα: {', '.join(in_fail)}.</b> Απρογραμμάτιστη στάση χωρίς προειδοποίηση, με κόστος επισκευής βλάβης. "
                        f"Η γραμμή δέχεται την επίπτωση (δες «Η γραμμή τώρα»).")
    if in_maint:
        callout("maint", f"<b>Σε συντήρηση τώρα: {', '.join(in_maint)}.</b> Η γραμμή δέχεται την επίπτωση της στάσης "
                         f"(δες «Η γραμμή τώρα» στην οθόνη HMI).")
    if n_alarm:
        names = ", ".join(r["s"] for r in ranking if r["st"]["level"] == "alarm")
        callout("alarm", f"<b>Σύσταση: προγραμματισμένη συντήρηση τώρα: {names}.</b> Πρώτα ο σταθμός <b>{first['s']}</b>: "
                         f"κόστος συντήρησης {cfg['cost_m'][first['s']]:,.0f} € αντί για {cfg['cost_f'][first['s']]:,.0f} € "
                         f"σε περίπτωση βλάβης (εξοικονόμηση {first['saving']:,.0f} €).".replace(",", "."))
    elif n_warn:
        names = ", ".join(r["s"] for r in ranking if r["st"]["level"] == "warn")
        callout("warn", f"<b>Προειδοποίηση: προγραμματίστε συντήρηση σύντομα: {names}.</b> Κανένας σταθμός δεν έχει "
                        f"φτάσει ακόμα στο κατώφλι ({theta} κύκλοι).")
    elif not (in_maint or in_fail):
        callout("ok", "<b>Σύσταση: συνέχιση λειτουργίας.</b> Όλοι οι σταθμοί είναι πάνω από το κατώφλι προειδοποίησης.")

    def render_hmi():
        line_view(states)

        # Ιστορικό RUL ανά σταθμό
        cols = st.columns(4)
        for col, s in zip(cols, STATIONS):
            sd = states[s]
            past = sd["eng"].iloc[:sd["cycle"]]
            f = go.Figure(go.Scatter(x=past["cycle"], y=past["pred_smooth"], mode="lines", line=dict(color="#3B82F6", width=2)))
            f.add_hline(y=theta, line_color="#EF4444", line_dash="dash", line_width=1)
            f.add_hline(y=theta + WARN_MARGIN, line_color="#F59E0B", line_dash="dot", line_width=1)
            f.update_layout(title=dict(text=f"{s}: ιστορικό RUL", font=dict(size=12)), showlegend=False)
            f.update_xaxes(range=[1, sd["n"]], title=None)
            f.update_yaxes(range=[0, 135], title=None)
            with col:
                show(f, 170)

        # Η γραμμή τώρα
        ev_done = [o for o in orders if o[1] <= T]
        ev_cost = sum(order_cost(o, cfg["delay_cost"], cfg["repair_maint"], cfg["repair_fail"]) for o in ev_done)
        traj = line_trajectory(tuple(orders), Tmax)
        base_t = baseline_trajectory(Tmax)
        section("Η γραμμή τώρα · προσομοίωση SimPy με τις εντολές συντήρησης που έχεις δώσει, σε σύγκριση με γραμμή χωρίς στάσεις")
        q_now = {s_: traj["queues"][s_][T] for s_ in STATIONS}
        worst = max(q_now, key=q_now.get)
        fr, fb = traj["flow_recent"][T], base_t["flow_recent"][T]
        d_wip = traj["wip"][T] - base_t["wip"][T]
        d_flow = "" if (np.isnan(fr) or np.isnan(fb)) else f"{(fr - fb) * 60:+.0f} λεπτά έναντι χωρίς στάση"
        kpi_row([
            kpi("Προϊόντα στη γραμμή", f"{traj['wip'][T]:.0f}", "", f"{d_wip:+.0f} έναντι χωρίς στάση", level="info"),
            kpi(f"Μέσος χρόνος στη γραμμή ({RECENT_H} ώρες)", "—" if np.isnan(fr) else f"{fr * 60:.0f}", "λεπτά", d_flow),
            kpi(f"Παραγωγή ({RECENT_H} ώρες)", f"{traj['done_recent'][T]:.1f}", "προϊόντα/ώρα",
                f"{traj['done_recent'][T] - base_t['done_recent'][T]:+.1f} έναντι χωρίς στάση"),
            kpi("Μεγαλύτερη ουρά", f"{q_now[worst]:.0f}", "προϊόντα", worst),
            kpi("Κόστος συμβάντων", eur(ev_cost), "€", f"{len(ev_done)} συμβάντα ως τώρα (καθυστέρηση + επισκευή)", level="info"),
        ])
        hrs = np.arange(0, T + 1)
        figw = go.Figure()
        figw.add_trace(go.Scatter(x=hrs, y=base_t["wip"][:T + 1], name="Χωρίς στάσεις", line=dict(color="#64748B", width=1.5)))
        figw.add_trace(go.Scatter(x=hrs, y=traj["wip"][:T + 1], name="Με τις εντολές σου", line=dict(color="#3B82F6", width=2.5)))
        for s_, t0, d, k in orders:
            if t0 <= T:
                figw.add_vrect(x0=t0, x1=t0 + d, fillcolor="#EF4444" if k == "fail" else "#22D3EE", opacity=0.15, line_width=0,
                               annotation_text=f"{s_} · {'βλάβη' if k == 'fail' else 'συντήρηση'}",
                               annotation_position="top left", annotation_font_size=11)
        figw.update_layout(title="Προϊόντα που βρίσκονται στη γραμμή (ουρά) ανά ώρα", xaxis_title="Ώρα λειτουργίας",
                           yaxis_title="Προϊόντα στη γραμμή")
        figw.update_xaxes(range=[0, Tmax])
        show(figw, 280)
        if not orders:
            st.caption("Δώσε μια εντολή συντήρησης ή προκάλεσε βλάβη στην καρτέλα «Προτεραιότητα και σενάρια» για να δεις την επίπτωση εδώ ή πάτα DEMO.")

        # Πίνακας συναγερμών
        section("Συμβάντα συναγερμών")
        events = []
        for s in STATIONS:
            sd = states[s]
            past = sd["eng"]["pred_smooth"].iloc[:sd["cycle"]]
            for level, hit, msg in (("warn", past[past <= theta + WARN_MARGIN], f"Η εκτιμώμενη RUL έπεσε κάτω από {theta + WARN_MARGIN} κύκλους: προγραμματίστε συντήρηση"),
                                    ("alarm", past[past <= theta], f"Η εκτιμώμενη RUL έπεσε κάτω από το κατώφλι ({theta} κύκλοι): συντήρηση τώρα")):
                if len(hit):
                    events.append((LEVEL_RANK[level], STATIONS.index(s), level, s, sd, int(sd["eng"]["cycle"].iloc[hit.index[0]]), msg))
        events.sort(key=lambda e: (e[0], e[1]))
        widths = [1.5, 1.7, 0.8, 5, 1.1]
        hc = st.columns(widths)
        for col, label in zip(hc, ["Σοβαρότητα", "Μηχανή", "Κύκλος", "Περιγραφή", "Ενέργεια"]):
            col.html(f'<div class="al-h">{label}</div>')
        if not events:
            callout("ok", "Κανένας ενεργός συναγερμός.")
        for _, _, level, s, sd, cyc, msg in events:
            key = f"ack_{s}_{sd['unit']}_{level}"
            acked = st.session_state.get(key, False)
            rc = st.columns(widths, vertical_alignment="center")
            rc[0].html(f'<div class="al-c"><span class="sev t-{level}"><span class="dot d-{level}"></span>'
                       f'{"ΣΥΝΑΓΕΡΜΟΣ" if level == "alarm" else "ΠΡΟΕΙΔΟΠΟΙΗΣΗ"}</span></div>')
            rc[1].html(f'<div class="al-c">{s} <span class="mid">· κινητήρας {sd["unit"]}</span></div>')
            rc[2].html(f'<div class="al-c al-m">{cyc}</div>')
            rc[3].html(f'<div class="al-c">{msg}</div>')
            if acked:
                rc[4].html('<div class="al-c ackd">Επιβεβαιώθηκε</div>')
            elif rc[4].button("ACK", key=f"btn_{key}"):
                st.session_state[key] = True
                st.rerun(scope="fragment")

    if kiosk:
        render_hmi()
        tab_st = tab_shap = tab_prio = tab_cost = tab_about = None
    else:
        tab_hmi, tab_st, tab_shap, tab_prio, tab_cost, tab_about = st.tabs(
            ["HMI γραμμής", "Σταθμός εστίασης", "Γιατί (SHAP)", "Προτεραιότητα και σενάρια", "Κόστος και στρατηγικές", "Σχετικά"])
        with tab_hmi:
            render_hmi()

    # ---------------- Σταθμός εστίασης ----------------
    if tab_st is not None:
        with tab_st:
            a, b = st.columns(2)
            past = fs["eng"].iloc[:fs["cycle"]]
            n = fs["n"]
            true_series = [min(int(rul_final[fs["unit"]]) + (n - c), RUL_CAP) for c in past["cycle"]]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=past["cycle"], y=true_series, name="Πραγματική RUL", line=dict(color="#64748B", width=1.5)))
            fig.add_trace(go.Scatter(x=past["cycle"], y=past["pred_smooth"], name="Εκτίμηση (εξομαλυμένη)",
                                     line=dict(color="#3B82F6", width=2.5)))
            fig.add_hline(y=theta, line_dash="dash", line_color="#EF4444", line_width=1, annotation_text="κατώφλι θ")
            fig.update_layout(title=f"{focus} (κινητήρας {fs['unit']}): υπολειπόμενη ωφέλιμη ζωή (RUL)",
                              xaxis_title="Κύκλος του κινητήρα", yaxis_title="RUL (κύκλοι)")
            fig.update_xaxes(range=[1, n])
            fig.update_yaxes(range=[0, 135])
            with a:
                show(fig, 380)
            chosen = b.multiselect("Αισθητήρες", [f for f in features if f.startswith("s")], default=DEFAULT_SENSORS)
            fig2 = go.Figure()
            for i, s_ in enumerate(chosen):
                fig2.add_trace(go.Scatter(x=past["cycle"], y=(past[s_] - lo[s_]) / (hi[s_] - lo[s_] + 1e-9), name=s_,
                                          line=dict(color=SENSOR_COLORS[i % len(SENSOR_COLORS)], width=1.5)))
            fig2.update_layout(title="Αισθητήρες (κανονικοποιημένοι με την περιοχή τιμών της εκπαίδευσης)",
                               xaxis_title="Κύκλος του κινητήρα", yaxis_title="Τιμή (0 έως 1)")
            fig2.update_xaxes(range=[1, n])
            with b:
                show(fig2, 380)

    # ---------------- Γιατί (SHAP) ----------------
    if tab_shap is not None:
        with tab_shap:
            X_row = fs["eng"][features].iloc[[fs["cycle"] - 1]]
            sv = explainer.shap_values(X_row)[0]
            base = float(np.ravel(explainer.expected_value)[0])
            ser = pd.Series(sv, index=features)
            top = ser.reindex(ser.abs().sort_values(ascending=False).index).head(8)
            fig3 = go.Figure(go.Bar(x=top.values[::-1], y=[f"{f} = {X_row[f].iloc[0]:.2f}" for f in top.index[::-1]],
                                    orientation="h", marker_color=["#EF4444" if v < 0 else "#3B82F6" for v in top.values[::-1]]))
            fig3.update_layout(title=f"{focus}: πώς προκύπτει η πρόβλεψη του κύκλου {fs['cycle']}: "
                                     f"μέση πρόβλεψη {base:.0f} → {model.predict(X_row)[0]:.0f}",
                               xaxis_title="Συνεισφορά στην πρόβλεψη (κύκλοι)")
            show(fig3, 430)
            st.caption("Κόκκινο: ο αισθητήρας μειώνει την εκτιμώμενη RUL (δείχνει φθορά). Μπλε: την αυξάνει. "
                       "Οι τιμές SHAP αφορούν την ακατέργαστη πρόβλεψη του τρέχοντος κύκλου, πριν την εξομάλυνση.")

    # ---------------- Προτεραιότητα και σενάρια ----------------
    if tab_prio is not None:
        with tab_prio:
            section("Σειρά συντήρησης")
            st.caption("Πρώτα οι σταθμοί σε συναγερμό, μετά σε προειδοποίηση. Μέσα στην ίδια κατάσταση προηγείται ο σταθμός "
                       "όπου μια βλάβη θα κόστιζε περισσότερο στη γραμμή.")
            df = pd.DataFrame([{
                "Σειρά": i + 1, "Σταθμός": r["s"], "Κατάσταση": LEVEL_LABEL[r["st"]["level"]],
                "Εκτιμώμενη RUL": round(r["st"]["est"]), "Κόστος συντήρησης (€)": round(cfg["cost_m"][r["s"]]),
                "Κόστος βλάβης (€)": round(cfg["cost_f"][r["s"]]), "Εξοικονόμηση αν συντηρηθεί (€)": round(r["saving"]),
            } for i, r in enumerate(ranking)])
            st.dataframe(df, hide_index=True, width="stretch")

            section("Εντολές εργασίας")
            st.caption("Η εντολή σταματά τον σταθμό για τη διάρκεια της συντήρησης, η γραμμή παίρνει την επίπτωση και η "
                       "μηχανή ξαναρχίζει σαν καινούργια. Η εντολή δεν αποστέλλεται πουθενά, είναι προσομοίωση.")
            cols = st.columns(4)
            for col, s_ in zip(cols, STATIONS):
                sd = states[s_]
                down = sd["level"] in DOWN
                with col:
                    st.caption(f"**{s_}**" + (f" · {LEVEL_LABEL[sd['level']].lower()}" if down else ""))
                    if st.button("Εντολή συντήρησης", key=f"btn_wo_{s_}", disabled=down, width="stretch",
                                 help=f"Προγραμματισμένη στάση {cfg['down_maint']} ωρών. Σε πράσινο σταθμό είναι πρόωρη συντήρηση."):
                        st.session_state.orders = list(orders) + [(s_, T, cfg["down_maint"], "maint")]
                        st.rerun(scope="fragment")
                    if st.button("Προκάλεσε βλάβη", key=f"btn_fail_{s_}", disabled=down, width="stretch",
                                 help=f"Απρογραμμάτιστη στάση {cfg['down_fail']} ωρών με κόστος επισκευής βλάβης."):
                        st.session_state.orders = list(orders) + [(s_, T, cfg["down_fail"], "fail")]
                        st.rerun(scope="fragment")
            if st.button("Επαναφορά εντολών", key="btn_reset_orders", disabled=not orders):
                st.session_state.orders = []
                st.rerun(scope="fragment")
            if orders:
                st.caption("Συμβάντα: " + "; ".join(f"{'βλάβη' if k == 'fail' else 'συντήρηση'} {s_} στον χρόνο {t0} ({d} ώρες)"
                                                    for s_, t0, d, k in orders))
            st.caption("Η συντήρηση δίνεται οποτεδήποτε (πρώτα ιδανικά σε προειδοποίηση ή συναγερμό: σε πράσινο σταθμό χάνεται "
                       "ωφέλιμη ζωή). Η βλάβη προσομοιώνει απρογραμμάτιστη στάση. Σε πραγματικό εργοστάσιο η εντολή συντήρησης "
                       "θα έφευγε προς το σύστημα συντήρησης (CMMS).")

            section("Σενάριο «τι θα γίνει αν»: πόσο κοστίζει στη γραμμή μια βλάβη, ανάλογα με τον σταθμό και τη διάρκεια")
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
            figb = go.Figure(go.Bar(x=STATIONS, y=scn_df["Συνολικό κόστος βλάβης (€)"], marker_color="#EF4444"))
            figb.update_layout(title=f"Κόστος μιας βλάβης {scn_h} ωρών ανά σταθμό", yaxis_title="€")
            show(figb, 300)
            st.caption("Οι σταθμοί πριν από το στενό σημείο (κοπή) και το ίδιο το στενό σημείο (συναρμολόγηση) κοστίζουν "
                       "πολύ περισσότερο από όσους βρίσκονται μετά (έλεγχος, συσκευασία): μια στάση δημιουργεί ουρά που "
                       "χρειάζεται πολλή ώρα για να αδειάσει.")

    # ---------------- Κόστος και στρατηγικές ----------------
    if tab_cost is not None:
        with tab_cost:
            cm, cf = cfg["cost_m"][focus], cfg["cost_f"][focus]
            section(f"Γεγονότα στον σταθμό {focus} · προσομοίωση SimPy, 20 επαναλήψεις")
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
            section(f"Σύγκριση στρατηγικών συντήρησης για τον σταθμό {focus} · ενημερώνεται με τα κόστη, τις διάρκειες στάσης και το θ")
            summary, thetas, theta_costs = strategy_summary(cm, cf, theta)
            st.dataframe(summary, hide_index=True, width="stretch")
            fig5 = go.Figure(go.Scatter(x=thetas, y=theta_costs, mode="lines", line=dict(color="#3B82F6", width=2.5)))
            fig5.add_vline(x=theta, line_dash="dash", line_color="#94A3B8", annotation_text="το θ σου")
            fig5.update_layout(title="Κόστος της προβλεπτικής στρατηγικής ανάλογα με το κατώφλι θ",
                               xaxis_title="Κατώφλι θ (κύκλοι RUL)", yaxis_title="€ ανά ώρα λειτουργίας")
            show(fig5, 320)
            st.caption("Μικρό θ: η συντήρηση γίνεται αργά και κάποιες μηχανές χαλούν πριν. Μεγάλο θ: συντηρούμε πολύ νωρίς "
                       "και χάνουμε ωφέλιμη ζωή. Τα νούμερα προκύπτουν από τις προβλέψεις εκτός δείγματος των 100 κινητήρων "
                       "εκπαίδευσης (notebook 03).")

    # ---------------- Σχετικά ----------------
    if tab_about is not None:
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
- Τα κόστη, οι χρόνοι επεξεργασίας, οι διάρκειες στάσης και το κόστος επισκευής (ίδιο για όλους τους σταθμούς) είναι παραδοχές.
- Οι μηχανές ευθυγραμμίζονται ώστε να τελειώνουν την ίδια χρονική στιγμή· οι πιο σύντομες ξεκινούν «μετά» (μένουν στον πρώτο κύκλο).
- Το dashboard χρησιμοποιεί το random forest. Το LSTM του notebook 04 είναι ακριβέστερο στην εκτίμηση, αλλά στο
  κόστος συντήρησης δεν έδωσε ουσιαστική διαφορά.
- Η πραγματική RUL φαίνεται μόνο επειδή τα δεδομένα είναι ιστορικά.
""")

    if st.session_state.play:
        time.sleep({"αργά": 0.6, "κανονικά": 0.25, "γρήγορα": 0.05}[speed])
        st.session_state.advance = True
        try:
            st.rerun(scope="fragment")
        except StreamlitAPIException:  # το πρώτο πέρασμα μετά από κουμπί της κεφαλίδας (π.χ. DEMO) δεν είναι fragment rerun
            st.rerun()


live_view(cfg)
