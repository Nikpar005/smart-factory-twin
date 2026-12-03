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

# ---------------- Γλώσσα (ΕΛ / EN) ----------------
if "lang" not in st.session_state:
    st.session_state.lang = "en" if st.query_params.get("lang") == "en" else "el"
LANG = st.session_state.lang if st.session_state.lang in ("el", "en") else "el"


def tr(el, en):
    """Επιστρέφει το ελληνικό ή το αγγλικό κείμενο ανάλογα με τη γλώσσα που διάλεξε ο χρήστης."""
    return en if LANG == "en" else el


STATION_EN = {"Κοπή": "Cutting", "Συναρμολόγηση": "Assembly", "Έλεγχος": "Inspection", "Συσκευασία": "Packaging"}


def sn(station):
    """Εμφανιζόμενο όνομα σταθμού (τα εσωτερικά κλειδιά παραμένουν ελληνικά)."""
    return STATION_EN[station] if LANG == "en" else station

DEFAULT_SENSORS = ["s11", "s4", "s12", "s7", "s9"]
WARN_MARGIN = 20  # η προειδοποίηση ξεκινά WARN_MARGIN κύκλους πάνω από το κατώφλι θ
SENSOR_COLORS = ["#3B82F6", "#22D3EE", "#A78BFA", "#94A3B8", "#E2E8F0"]  # χωρίς πράσινο, κεχριμπαρί, κόκκινο
LEVEL_RANK = {"alarm": 0, "warn": 1, "ok": 2, "maint": 3, "fail": 3}
LEVEL_TEXT = {"alarm": ("Συναγερμός", "Alarm"), "warn": ("Προειδοποίηση", "Warning"), "ok": ("Κανονικά", "Normal"),
              "maint": ("Σε συντήρηση", "In maintenance"), "fail": ("Βλάβη · επισκευή", "Failure · repair")}


def lvl(level):
    return tr(*LEVEL_TEXT[level])


SPEEDS = {"slow": ("αργά", "slow", 0.6), "normal": ("κανονικά", "normal", 0.25), "fast": ("γρήγορα", "fast", 0.05)}
DOWN = ("maint", "fail")  # καταστάσεις όπου ο σταθμός είναι εκτός λειτουργίας
DEMO_START = 192  # κύκλος εκκίνησης του σεναρίου DEMO
RECENT_H = 10  # παράθυρο (ώρες) για τα στατιστικά ροής της γραμμής
# Στόχος για την πραγματική RUL στον τελευταίο κύκλο κάθε σταθμού (ώστε το demo να έχει διαφορετικές καταστάσεις)
DEFAULT_TARGETS = {"Κοπή": 30, "Συναρμολόγηση": 7, "Έλεγχος": 65, "Συσκευασία": 120}


# ---------------- Δεδομένα και μοντέλο ----------------
@st.cache_resource(show_spinner="Εκπαίδευση του μοντέλου RUL (μία φορά)... / Training the RUL model (once)...")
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
    rows = [(tr("Μετά τη βλάβη", "Run to failure"), reactive),
            (tr(f"Προληπτική (K = {best_k} ώρες, βέλτιστο)", f"Preventive (K = {best_k} h, optimal)"), prev[best_k]),
            (tr(f"Προβλεπτική (θ = {theta}, επιλογή σου)", f"Predictive (θ = {theta}, your choice)"), pred[theta]),
            (tr(f"Προβλεπτική (θ = {best_th}, βέλτιστο)", f"Predictive (θ = {best_th}, optimal)"), pred[best_th]),
            (tr("Ιδανική (άνω όριο)", "Ideal (upper bound)"), ideal)]
    df = pd.DataFrame({
        tr("Στρατηγική", "Strategy"): [r[0] for r in rows],
        tr("Κόστος (€ ανά ώρα λειτουργίας)", "Cost (€ per operating hour)"): [round(r[1][0], 2) for r in rows],
        tr("Μείωση σε σχέση με «μετά τη βλάβη»", "Reduction vs “run to failure”"): [f"{1 - r[1][0] / reactive[0]:.0%}" for r in rows],
        tr("Ποσοστό βλαβών", "Failure rate"): [f"{r[1][1]:.0%}" for r in rows],
    })
    return df, thetas, [pred[th][0] for th in thetas]


@st.cache_data(show_spinner="Προσομοίωση της γραμμής... / Simulating the line...")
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


@st.cache_data(show_spinner="Προσομοίωση της γραμμής... / Simulating the line...")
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
    """Ποσό με διαχωριστικό χιλιάδων ανάλογα με τη γλώσσα (1.234 στα ελληνικά, 1,234 στα αγγλικά)."""
    txt = f"{x:,.0f}"
    return txt if LANG == "en" else txt.replace(",", ".")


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
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:6px 0 12px}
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
.note{font-size:11.5px;color:#9CC1FF;margin-top:8px;line-height:1.35}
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

ABOUT = {
    "el": """**Τι είναι αυτό το twin.** Ένα εικονικό αντίγραφο μιας γραμμής παραγωγής τεσσάρων σταθμών. Κάθε σταθμός έχει δική του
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
- Το «δεν χάλασε τίποτα» στο ημερολόγιο συμβάντων υπολογίζεται εκ των υστέρων, με την πραγματική RUL των ιστορικών δεδομένων.
  Στην πράξη δεν είναι γνωστή και γι' αυτό χρειάζεται η εκτίμηση του twin.
""",
    "en": """
**What this twin is.** A virtual copy of a four-station production line. Each station has its own machine. At every cycle the
twin receives measurements, updates its estimate of the machine's condition, simulates the consequences of a stop on the line and
recommends a maintenance order.

| Component | What it does |
|---|---|
| Machine model | A random forest estimates each station's RUL from the sensors (notebooks 01 and 04) |
| Process model | SimPy simulation of the 4-station line (notebooks 02 and 03) |
| Decision | Maintain when the estimate falls below θ; order by failure cost (notebook 03) |
| Explanation | SHAP values (notebook 05) |
| Feeding the decision back | The work order stops the station in the simulation, the line takes the impact and the machine restarts |

**Limitations.**
- The decision is fed back **inside the simulation**: there is no physical system to receive the order.
- There is no real line. The NASA C-MAPSS data is a simulation of engines and **each station takes one engine as a stand-in for
  its machine**: this is a modelling assumption. The “live” stream is a replay.
- Costs, processing times, downtimes and the repair cost (the same for all stations) are assumptions.
- Machines are aligned so that they end at the same moment; shorter ones start “later” (they stay on their first cycle).
- The dashboard uses the random forest. The LSTM of notebook 04 estimates more accurately, but made no meaningful difference to
  maintenance cost.
- The true RUL is visible only because the data is historical.
- “Nothing broke” in the event log is computed in hindsight, using the true RUL of the historical data. In practice it is unknown,
  which is why the twin's estimate is needed.
""",
}


# ---------------- Πλευρική στήλη ----------------
if "kiosk" not in st.session_state:
    st.session_state.kiosk = st.query_params.get("kiosk") == "1"
kiosk = st.session_state.kiosk
st.html(CSS + (KIOSK_CSS if kiosk else ""))

st.sidebar.markdown("#### Smart Factory Twin")
st.sidebar.html(f'<div class="sbnote"><b>{tr("Κατάσταση: προσομοίωση.", "Status: simulation.")}</b> '
                + tr("Δεν υπάρχει σύνδεση με φυσικές μηχανές. Τα δεδομένα είναι αναπαραγωγή NASA C-MAPSS και οι εντολές "
                     "συντήρησης προσομοιώνονται.",
                     "There is no connection to physical machines. The data is a replay of NASA C-MAPSS and maintenance "
                     "orders are simulated.") + '</div>')
all_units = sorted(test["unit"].unique())
lengths = test.groupby("unit")["cycle"].max()

defaults, used = {}, set()
for name, target in DEFAULT_TARGETS.items():
    pool = [u for u in all_units if lengths[u] >= 100 and u not in used]
    pick = 34 if name == "Συναρμολόγηση" else min(pool, key=lambda u: abs(int(rul_final[u]) - target))
    defaults[name] = pick
    used.add(pick)

st.session_state["_defaults"] = defaults
with st.sidebar.expander(tr("Μηχανή ανά σταθμό", "Machine per station"), expanded=False):
    assign = {}
    for name in STATIONS:
        assign[name] = st.selectbox(sn(name), all_units, index=all_units.index(defaults[name]), key=f"unit_{name}")

with st.sidebar.expander(tr("Κατώφλι συντήρησης", "Maintenance threshold"), expanded=True):
    theta = st.slider(tr("Κατώφλι θ (κύκλοι RUL)", "Threshold θ (RUL cycles)"), 5, 60, 11,
                      help=tr("Συντήρηση όταν η εξομαλυμένη εκτίμηση RUL πέσει κάτω από το θ.",
                              "Maintenance when the smoothed RUL estimate falls below θ."))

with st.sidebar.expander(tr("Παραδοχές κόστους", "Cost assumptions"), expanded=False):
    repair_fail = st.number_input(tr("Επισκευή βλάβης (€)", "Failure repair (€)"), 0, 100000, 3000, step=500)
    repair_maint = st.number_input(tr("Προγραμματισμένη συντήρηση (€)", "Planned maintenance (€)"), 0, 100000, 500, step=100)
    delay_cost = st.number_input(tr("Κόστος καθυστέρησης (€ ανά προϊόν-ώρα)", "Delay cost (€ per product-hour)"), 0.0, 100.0, 4.0, step=0.5)
    down_fail = st.slider(tr("Διάρκεια στάσης λόγω βλάβης (ώρες)", "Downtime after a failure (hours)"), 1, 24, 8)
    down_maint = st.slider(tr("Διάρκεια προγραμματισμένης στάσης (ώρες)", "Planned downtime (hours)"), 1, 12, 2)
    st.caption(tr("Τα κόστη και οι χρόνοι είναι παραδοχές, όχι μετρήσεις.", "Costs and times are assumptions, not measurements."))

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
if st.session_state.get("speed") not in SPEEDS:
    st.session_state.speed = "normal"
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
    st.session_state.speed = "normal"
    st.session_state.focus = "Συναρμολόγηση"
    st.session_state.pop("advance", None)
    st.session_state.demo = dict(step=0, t=0)


def stop_demo():
    st.session_state.demo = None
    st.session_state.play = False


h1, hb, hl, h2 = st.columns([5, 1.5, 1.1, 2], vertical_alignment="center")
h1.html('<div class="topbar" style="border:0;margin:0;padding:0"><div><div class="brand">Smart Factory Twin</div>'
        f'<div class="brand-sub">{tr("Παρακολούθηση γραμμής παραγωγής και προβλεπτική συντήρηση", "Production line monitoring and predictive maintenance")}</div></div>'
        f'<div class="chips"><span class="chip chip-sim">● {tr("ΠΡΟΣΟΜΟΙΩΣΗ", "SIMULATION")}</span>'
        f'<span class="chip">{tr("Πηγή δεδομένων: αναπαραγωγή NASA C-MAPSS", "Data source: NASA C-MAPSS replay")}</span>'
        f'<span class="chip chip-off">○ {tr("Σύνδεση με φυσικές μηχανές: καμία", "Connection to physical machines: none")}</span>'
        f'<span class="chip">{tr("Εντολές: προσομοιωμένες", "Orders: simulated")}</span></div></div>')
if st.session_state.demo:
    hb.button(tr("■ Τέλος DEMO", "■ End DEMO"), key="btn_demo_stop", on_click=stop_demo, width="stretch")
else:
    hb.button("▶ DEMO", key="btn_demo", on_click=start_demo, type="primary", width="stretch",
              help=tr("Αυτόματο σενάριο παρουσίασης: κανονική λειτουργία, προειδοποίηση, εντολή συντήρησης, επανεκκίνηση "
                      "και μια τυχαία βλάβη για σύγκριση.",
                      "Automatic presentation scenario: normal operation, warning, maintenance order, restart and a "
                      "random failure for comparison."))
hl.radio("Language", ["el", "en"], format_func=lambda x: {"el": "ΕΛ", "en": "EN"}[x], key="lang", horizontal=True,
         label_visibility="collapsed")
h2.toggle(tr("Πλήρης οθόνη HMI", "Fullscreen HMI"), key="kiosk",
          help=tr("Κρύβει την πλευρική στήλη και δείχνει μόνο την οθόνη του χειριστή. Για πλήρη οθόνη του browser πάτα F11.",
                  "Hides the sidebar and shows only the operator screen. Press F11 for browser fullscreen."))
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


def cost_of(order, cfg):
    return order_cost(order, cfg["delay_cost"], cfg["repair_maint"], cfg["repair_fail"])


def order_outcomes(orders, cfg):
    """Για κάθε εντολή: τι θα γινόταν χωρίς αυτήν. Χρησιμοποιεί την πραγματική RUL των ιστορικών δεδομένων
    (στην πράξη δεν είναι γνωστή), γι' αυτό η σύγκριση είναι εκ των υστέρων."""
    out = []
    for i, o in enumerate(orders):
        s, t0, d, k = o
        sd = station_state(s, t0, cfg, [p for p in orders[:i] if p[0] == s])
        res = dict(order=o, cost=cost_of(o, cfg), true=sd["true"])
        if k == "maint":
            res["prevented"] = sd["true"] < RUL_CAP  # RUL = 125 σημαίνει ότι η μηχανή δεν έχει αρχίσει να φθείρεται
            res["fail_t"] = t0 + sd["true"]
            res["alt_cost"] = cost_of((s, t0, cfg["down_fail"], "fail"), cfg)
            res["avoided"] = res["alt_cost"] - res["cost"] if res["prevented"] else 0.0
        else:
            res["alt_cost"] = cost_of((s, t0, cfg["down_maint"], "maint"), cfg)
        out.append(res)
    return out


def outcome_text(r):
    s, t0, d, k = r["order"]
    if k == "fail":
        return tr(f"Βλάβη χωρίς προειδοποίηση. Μια προγραμματισμένη συντήρηση θα κόστιζε {eur(r['alt_cost'])} € αντί για {eur(r['cost'])} €.",
                  f"Failure without warning. Planned maintenance would have cost €{eur(r['alt_cost'])} instead of €{eur(r['cost'])}.")
    if r["prevented"]:
        return tr(f"✔ Δεν χάλασε τίποτα: χωρίς τη συντήρηση θα έσπαγε σε ~{r['true']} κύκλους (χρόνος {r['fail_t']}) με κόστος "
                  f"{eur(r['alt_cost'])} €. Πλήρωσες {eur(r['cost'])} €: εξοικονόμηση ≈ {eur(r['avoided'])} €.",
                  f"✔ Nothing broke: without the maintenance it would have failed in ~{r['true']} cycles (time {r['fail_t']}), costing "
                  f"€{eur(r['alt_cost'])}. You paid €{eur(r['cost'])}: saving ≈ €{eur(r['avoided'])}.")
    return tr("Πρόωρη συντήρηση: η μηχανή ήταν ακόμα υγιής (RUL ≥ 125), άρα δεν αποτράπηκε βλάβη και χάθηκε ωφέλιμη ζωή.",
              "Early maintenance: the machine was still healthy (RUL ≥ 125), so no failure was prevented and useful life was lost.")


def priority_table(states, cfg):
    rows = []
    for st_ in states.values():
        s = st_["station"]
        rows.append(dict(s=s, st=st_, saving=cfg["cost_f"][s] - cfg["cost_m"][s]))
    rows.sort(key=lambda r: (LEVEL_RANK[r["st"]["level"]], -r["saving"], r["st"]["est"]))
    return rows


def machine_card(sd, theta, focus, note=""):
    lv = sd["level"]
    down = lv in DOWN
    pct = 0 if down else max(0.0, min(100.0, sd["est"] / RUL_CAP * 100))
    rul = "—" if down else f"{sd['est']:.0f}"
    foc = " focus" if sd["station"] == focus else ""
    note_html = f'<div class="note">{note}</div>' if note else ""
    return (f'<div class="mach m-{lv}{foc}"><div class="mh"><img src="{icon_uri(sd["station"])}" alt="">'
            f'<div><div class="mn">{sn(sd["station"])}</div><div class="mid">{tr("Κινητήρας", "Engine")} {sd["unit"]}</div></div>'
            f'</div>'
            f'<div class="rul"><span class="n">{rul}</span><span class="u">{tr("κύκλοι RUL", "RUL cycles")}</span>'
            f'<div class="st t-{lv}"><span class="dot d-{lv}"></span>{lvl(lv)}</div></div>'
            f'<div class="bar"><i class="bf-{lv}" style="width:{pct:.1f}%"></i>'
            f'<b style="left:{theta / RUL_CAP * 100:.1f}%"></b><b style="left:{(theta + WARN_MARGIN) / RUL_CAP * 100:.1f}%"></b></div>'
            f'<div class="bl"><span>0</span><span>θ {theta}</span><span>{theta + WARN_MARGIN}</span><span>{RUL_CAP}</span></div>'
            f'<div class="mf"><span>{tr("Κύκλος", "Cycle")} {sd["cycle"]} / {sd["n"]}</span>'
            f'<span>{tr("Πραγματική RUL", "True RUL")} {sd["true"]}</span></div>{note_html}</div>')


def line_view(states, notes):
    parts = []
    for i, s in enumerate(STATIONS):
        parts.append(machine_card(states[s], cfg["theta"], st.session_state.focus, notes.get(s, "")))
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
    m = next((r for r in order_outcomes(st.session_state.orders, cfg) if r["order"][3] == "maint"), None)
    keep = outcome_text(m) if m else ""
    th = cfg["theta"] + WARN_MARGIN
    notes = {
        0: tr("<b>DEMO 1/5 · Κανονική λειτουργία.</b> Το twin διαβάζει τους αισθητήρες κάθε μηχανής και εκτιμά πόσους κύκλους "
              "ζωής απομένουν (RUL). Όλοι οι σταθμοί είναι ακόμα πράσινοι.",
              "<b>DEMO 1/5 · Normal operation.</b> The twin reads each machine's sensors and estimates how many cycles of life "
              "remain (RUL). All stations are still green."),
        1: tr(f"<b>DEMO 2/5 · Προειδοποίηση στη Συναρμολόγηση.</b> Η εκτιμώμενη RUL έπεσε κάτω από {th} κύκλους. Η μηχανή δεν έχει "
              "χαλάσει, αλλά το twin προτείνει προγραμματισμένη συντήρηση. Είναι το στενό σημείο της γραμμής.",
              f"<b>DEMO 2/5 · Warning at Assembly.</b> The estimated RUL fell below {th} cycles. The machine has not failed, but "
              "the twin recommends planned maintenance. It is the bottleneck of the line."),
        2: tr(f"<b>DEMO 3/5 · Εντολή συντήρησης (προσομοιωμένη).</b> Ο σταθμός σταμάτησε {cfg['down_maint']} ώρες. Δες στην "
              "«Η γραμμή τώρα» την ουρά να ανεβαίνει και το κόστος του συμβάντος.",
              f"<b>DEMO 3/5 · Maintenance order (simulated).</b> The station stopped for {cfg['down_maint']} hours. See the queue "
              "rise and the event cost in “The line now”."),
        3: tr(f"<b>DEMO 4/5 · Η μηχανή ξαναρχίζει σαν καινούργια.</b> {keep}",
              f"<b>DEMO 4/5 · The machine restarts as new.</b> {keep}"),
        4: tr(f"<b>DEMO 5/5 · Για σύγκριση: τυχαία βλάβη στην Κοπή, χωρίς προειδοποίηση.</b> Στάση {cfg['down_fail']} ωρών. Για την "
              f"Κοπή μια προγραμματισμένη συντήρηση θα κόστιζε {eur(cm)} € και η βλάβη {eur(cf)} €.",
              f"<b>DEMO 5/5 · For comparison: a random failure at Cutting, with no warning.</b> {cfg['down_fail']} hours of downtime. "
              f"For Cutting, planned maintenance would cost €{eur(cm)} and the failure €{eur(cf)}."),
        5: tr(f"<b>DEMO · Τέλος.</b> Συμπέρασμα: με προειδοποίηση η συντήρηση γίνεται όταν θέλουμε και κοστίζει λιγότερο "
              f"(Κοπή: {eur(cm)} € αντί για {eur(cf)} €). Πάτα «Τέλος DEMO» ή ξανά DEMO για επανάληψη.",
              f"<b>DEMO · End.</b> Takeaway: with a warning, maintenance happens when we choose and costs less "
              f"(Cutting: €{eur(cm)} instead of €{eur(cf)}). Press “End DEMO” or DEMO again to repeat."),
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
    c1.slider(tr("Χρόνος (κύκλοι λειτουργίας)", "Time (operating cycles)"), 1, Tmax, key="T")
    c2.toggle(tr("Αναπαραγωγή «ζωντανά»", "Live playback"), key="play")
    speed = c3.select_slider(tr("Ταχύτητα", "Speed"), options=list(SPEEDS), format_func=lambda k: SPEEDS[k][0 if LANG == "el" else 1],
                             key="speed")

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
    outs = [r for r in order_outcomes(orders, cfg) if r["order"][1] <= T]
    notes = {}
    for r in outs:  # τελευταίο γεγονός κάθε σταθμού
        s_, _t0, _d, k_ = r["order"]
        if k_ == "maint" and r["prevented"]:
            notes[s_] = tr(f"✔ Δεν χάλασε: αποτράπηκε βλάβη σε ~{r['true']} κύκλους", f"✔ Nothing broke: failure in ~{r['true']} cycles prevented")
        elif k_ == "fail":
            notes[s_] = tr("Βλάβη χωρίς προειδοποίηση", "Failure without warning")
        else:
            notes[s_] = tr("Πρόωρη συντήρηση", "Early maintenance")

    if not kiosk:
        st.radio(tr("Σταθμός εστίασης (για τα στοιχεία παρακάτω και τις καρτέλες «Σταθμός εστίασης» και «Γιατί»)",
                    "Focus station (for the figures below and the “Focus station” and “Why” tabs)"),
                 STATIONS, key="focus", horizontal=True, format_func=sn)
    focus = st.session_state.focus
    fs = states[focus]

    kpi_row([
        kpi(tr("Χρόνος λειτουργίας", "Operating time"), f"{T}", tr(f"/ {Tmax} κύκλοι", f"/ {Tmax} cycles"), level="info"),
        kpi(tr(f"Εκτιμώμενη RUL · {sn(focus)}", f"Estimated RUL · {sn(focus)}"), "—" if fs["level"] in DOWN else f"{fs['est']:.0f}",
            tr("κύκλοι", "cycles"), lvl(fs["level"]), level=fs["level"]),
        kpi(tr(f"Πραγματική RUL · {sn(focus)}", f"True RUL · {sn(focus)}"), f"{fs['true']}", tr("κύκλοι", "cycles"),
            tr("Γνωστή μόνο επειδή τα δεδομένα είναι ιστορικά (άνω όριο 125)", "Known only because the data is historical (cap 125)")),
        kpi(tr("Σφάλμα εκτίμησης", "Estimation error"), f"{fs['est'] - fs['true']:+.0f}", tr("κύκλοι", "cycles"),
            tr("εκτίμηση − πραγματική", "estimate − true")),
        kpi(tr("Συναγερμοί", "Alarms"), f"{n_alarm}", "",
            tr(f"{n_warn} προειδοποιήσεις · {len(in_maint) + len(in_fail)} εκτός λειτουργίας",
               f"{n_warn} warnings · {len(in_maint) + len(in_fail)} out of service"),
            level="alarm" if n_alarm else "warn" if n_warn else "ok"),
    ])

    first = ranking[0]
    if demo_note:
        callout("info", demo_note)
    if in_fail:
        callout("fail", tr(f"<b>Βλάβη τώρα: {', '.join(sn(x) for x in in_fail)}.</b> Απρογραμμάτιστη στάση χωρίς προειδοποίηση, με "
                           "κόστος επισκευής βλάβης. Η γραμμή δέχεται την επίπτωση (δες «Η γραμμή τώρα»).",
                           f"<b>Failure now: {', '.join(sn(x) for x in in_fail)}.</b> Unplanned downtime without warning, with failure "
                           "repair cost. The line takes the impact (see “The line now”)."))
    if in_maint:
        callout("maint", tr(f"<b>Σε συντήρηση τώρα: {', '.join(sn(x) for x in in_maint)}.</b> Η γραμμή δέχεται την επίπτωση της "
                            "στάσης (δες «Η γραμμή τώρα» στην οθόνη HMI).",
                            f"<b>In maintenance now: {', '.join(sn(x) for x in in_maint)}.</b> The line takes the impact of the "
                            "stop (see “The line now” on the HMI screen)."))
    if n_alarm:
        names = ", ".join(sn(r["s"]) for r in ranking if r["st"]["level"] == "alarm")
        cm_, cf_, sv_ = eur(cfg["cost_m"][first["s"]]), eur(cfg["cost_f"][first["s"]]), eur(first["saving"])
        callout("alarm", tr(f"<b>Σύσταση: προγραμματισμένη συντήρηση τώρα: {names}.</b> Πρώτα ο σταθμός <b>{sn(first['s'])}</b>: "
                            f"κόστος συντήρησης {cm_} € αντί για {cf_} € σε περίπτωση βλάβης (εξοικονόμηση {sv_} €).",
                            f"<b>Recommendation: planned maintenance now: {names}.</b> First station <b>{sn(first['s'])}</b>: "
                            f"maintenance cost €{cm_} instead of €{cf_} if it fails (saving €{sv_})."))
    elif n_warn:
        names = ", ".join(sn(r["s"]) for r in ranking if r["st"]["level"] == "warn")
        callout("warn", tr(f"<b>Προειδοποίηση: προγραμματίστε συντήρηση σύντομα: {names}.</b> Κανένας σταθμός δεν έχει φτάσει "
                           f"ακόμα στο κατώφλι ({theta} κύκλοι).",
                           f"<b>Warning: schedule maintenance soon: {names}.</b> No station has reached the threshold yet "
                           f"({theta} cycles)."))
    elif not (in_maint or in_fail):
        callout("ok", tr("<b>Σύσταση: συνέχιση λειτουργίας.</b> Όλοι οι σταθμοί είναι πάνω από το κατώφλι προειδοποίησης.",
                         "<b>Recommendation: continue operation.</b> All stations are above the warning threshold."))
    for r in outs:  # το «δεν χάλασε τίποτα» παραμένει ορατό μετά τη συντήρηση
        if r["order"][3] == "maint" and r["prevented"]:
            callout("ok", f"<b>{sn(r['order'][0])}.</b> " + outcome_text(r))

    def render_hmi():
        line_view(states, notes)

        # Ιστορικό RUL ανά σταθμό
        cols = st.columns(4)
        for col, s in zip(cols, STATIONS):
            sd = states[s]
            past = sd["eng"].iloc[:sd["cycle"]]
            f = go.Figure(go.Scatter(x=past["cycle"], y=past["pred_smooth"], mode="lines", line=dict(color="#3B82F6", width=2)))
            f.add_hline(y=theta, line_color="#EF4444", line_dash="dash", line_width=1)
            f.add_hline(y=theta + WARN_MARGIN, line_color="#F59E0B", line_dash="dot", line_width=1)
            f.update_layout(title=dict(text=tr(f"{sn(s)}: ιστορικό RUL", f"{sn(s)}: RUL history"), font=dict(size=12)), showlegend=False)
            f.update_xaxes(range=[1, sd["n"]], title=None)
            f.update_yaxes(range=[0, 135], title=None)
            with col:
                show(f, 170)

        # Η γραμμή τώρα
        ev_cost = sum(r["cost"] for r in outs)
        n_prev = sum(1 for r in outs if r["order"][3] == "maint" and r["prevented"])
        saved = sum(r["avoided"] for r in outs if r["order"][3] == "maint")
        traj = line_trajectory(tuple(orders), Tmax)
        base_t = baseline_trajectory(Tmax)
        section(tr("Η γραμμή τώρα · προσομοίωση SimPy με τις εντολές συντήρησης που έχεις δώσει, σε σύγκριση με γραμμή χωρίς στάσεις",
                   "The line now · SimPy simulation with the orders you gave, compared with a line without stops"))
        q_now = {s_: traj["queues"][s_][T] for s_ in STATIONS}
        worst = max(q_now, key=q_now.get)
        fr, fb = traj["flow_recent"][T], base_t["flow_recent"][T]
        d_wip = traj["wip"][T] - base_t["wip"][T]
        vs = tr("έναντι χωρίς στάση", "vs no stop")
        d_flow = "" if (np.isnan(fr) or np.isnan(fb)) else tr(f"{(fr - fb) * 60:+.0f} λεπτά {vs}", f"{(fr - fb) * 60:+.0f} min {vs}")
        kpi_row([
            kpi(tr("Προϊόντα στη γραμμή", "Products on the line"), f"{traj['wip'][T]:.0f}", "", f"{d_wip:+.0f} {vs}", level="info"),
            kpi(tr(f"Μέσος χρόνος στη γραμμή ({RECENT_H} ώρες)", f"Average time on the line ({RECENT_H} h)"),
                "—" if np.isnan(fr) else f"{fr * 60:.0f}", tr("λεπτά", "min"), d_flow),
            kpi(tr(f"Παραγωγή ({RECENT_H} ώρες)", f"Output ({RECENT_H} h)"), f"{traj['done_recent'][T]:.1f}",
                tr("προϊόντα/ώρα", "products/h"), f"{traj['done_recent'][T] - base_t['done_recent'][T]:+.1f} {vs}"),
            kpi(tr("Μεγαλύτερη ουρά", "Longest queue"), f"{q_now[worst]:.0f}", tr("προϊόντα", "products"), sn(worst)),
            kpi(tr("Κόστος συμβάντων", "Event cost"), eur(ev_cost), "€",
                tr(f"{len(outs)} συμβάντα ως τώρα (καθυστέρηση + επισκευή)", f"{len(outs)} events so far (delay + repair)"), level="info"),
            kpi(tr("Αποτράπηκαν βλάβες", "Failures prevented"), f"{n_prev}", "",
                tr(f"εξοικονόμηση ≈ {eur(saved)} €", f"saving ≈ €{eur(saved)}"), level="info"),
        ])
        hrs = np.arange(0, T + 1)
        figw = go.Figure()
        figw.add_trace(go.Scatter(x=hrs, y=base_t["wip"][:T + 1], name=tr("Χωρίς στάσεις", "No stops"), line=dict(color="#64748B", width=1.5)))
        figw.add_trace(go.Scatter(x=hrs, y=traj["wip"][:T + 1], name=tr("Με τις εντολές σου", "With your orders"), line=dict(color="#3B82F6", width=2.5)))
        for i_, (s_, t0, d, k) in enumerate(orders):
            if t0 <= T:
                label = tr("βλάβη", "failure") if k == "fail" else tr("συντήρηση", "maintenance")
                figw.add_vrect(x0=t0, x1=t0 + d, fillcolor="#EF4444" if k == "fail" else "#22D3EE", opacity=0.15, line_width=0,
                               annotation_text=f"{sn(s_)} · {label}", annotation_position="top left" if i_ % 2 == 0 else "bottom left", annotation_font_size=11)
        figw.update_layout(title=tr("Προϊόντα που βρίσκονται στη γραμμή (ουρά) ανά ώρα", "Products on the line (queue) per hour"),
                           xaxis_title=tr("Ώρα λειτουργίας", "Operating hour"), yaxis_title=tr("Προϊόντα στη γραμμή", "Products on the line"))
        figw.update_xaxes(range=[0, Tmax])
        show(figw, 280)
        if not orders:
            st.caption(tr("Δώσε μια εντολή συντήρησης ή προκάλεσε βλάβη στην καρτέλα «Προτεραιότητα και σενάρια» για να δεις την "
                          "επίπτωση εδώ ή πάτα DEMO.",
                          "Give a maintenance order or cause a failure in the “Priority and scenarios” tab to see the impact here, "
                          "or press DEMO."))

        # Ημερολόγιο συμβάντων
        if outs:
            section(tr("Ημερολόγιο συμβάντων · τι έγινε και τι θα γινόταν χωρίς την εντολή", "Event log · what happened and what would have happened without the order"))
            log = pd.DataFrame([{
                tr("Χρόνος", "Time"): r["order"][1],
                tr("Σταθμός", "Station"): sn(r["order"][0]),
                tr("Συμβάν", "Event"): tr("Βλάβη", "Failure") if r["order"][3] == "fail" else tr("Συντήρηση", "Maintenance"),
                tr("Κόστος (€)", "Cost (€)"): round(r["cost"]),
                tr("Αποτέλεσμα", "Outcome"): outcome_text(r),
            } for r in outs])
            st.dataframe(log, hide_index=True, width="stretch")
            st.caption(tr("Η σύγκριση γίνεται εκ των υστέρων με την πραγματική RUL των ιστορικών δεδομένων. Στην πράξη δεν είναι γνωστή, "
                          "γι' αυτό χρειάζεται η εκτίμηση του twin. Τα ποσά προκύπτουν από τις παραδοχές κόστους.",
                          "The comparison is made in hindsight using the true RUL of the historical data. In practice it is unknown, "
                          "which is why the twin's estimate is needed. Amounts follow the cost assumptions."))

        # Πίνακας συναγερμών
        section(tr("Συμβάντα συναγερμών", "Alarm events"))
        events = []
        for s in STATIONS:
            sd = states[s]
            past = sd["eng"]["pred_smooth"].iloc[:sd["cycle"]]
            for level, hit, msg in (
                    ("warn", past[past <= theta + WARN_MARGIN],
                     tr(f"Η εκτιμώμενη RUL έπεσε κάτω από {theta + WARN_MARGIN} κύκλους: προγραμματίστε συντήρηση",
                        f"Estimated RUL fell below {theta + WARN_MARGIN} cycles: schedule maintenance")),
                    ("alarm", past[past <= theta],
                     tr(f"Η εκτιμώμενη RUL έπεσε κάτω από το κατώφλι ({theta} κύκλοι): συντήρηση τώρα",
                        f"Estimated RUL fell below the threshold ({theta} cycles): maintenance now"))):
                if len(hit):
                    events.append((LEVEL_RANK[level], STATIONS.index(s), level, s, sd, int(sd["eng"]["cycle"].iloc[hit.index[0]]), msg))
        events.sort(key=lambda e: (e[0], e[1]))
        widths = [1.5, 1.7, 0.8, 5, 1.1]
        hc = st.columns(widths)
        for col, label in zip(hc, [tr("Σοβαρότητα", "Severity"), tr("Μηχανή", "Machine"), tr("Κύκλος", "Cycle"),
                                   tr("Περιγραφή", "Description"), tr("Ενέργεια", "Action")]):
            col.html(f'<div class="al-h">{label}</div>')
        if not events:
            callout("ok", tr("Κανένας ενεργός συναγερμός.", "No active alarm."))
        for _, _, level, s, sd, cyc, msg in events:
            key = f"ack_{s}_{sd['unit']}_{level}"
            acked = st.session_state.get(key, False)
            rc = st.columns(widths, vertical_alignment="center")
            sev = tr("ΣΥΝΑΓΕΡΜΟΣ", "ALARM") if level == "alarm" else tr("ΠΡΟΕΙΔΟΠΟΙΗΣΗ", "WARNING")
            rc[0].html(f'<div class="al-c"><span class="sev t-{level}"><span class="dot d-{level}"></span>{sev}</span></div>')
            rc[1].html(f'<div class="al-c">{sn(s)} <span class="mid">· {tr("κινητήρας", "engine")} {sd["unit"]}</span></div>')
            rc[2].html(f'<div class="al-c al-m">{cyc}</div>')
            rc[3].html(f'<div class="al-c">{msg}</div>')
            if acked:
                rc[4].html(f'<div class="al-c ackd">{tr("Επιβεβαιώθηκε", "Acknowledged")}</div>')
            elif rc[4].button("ACK", key=f"btn_{key}"):
                st.session_state[key] = True
                st.rerun(scope="fragment")

    tab_names = [tr("HMI γραμμής", "Line HMI"), tr("Σταθμός εστίασης", "Focus station"), tr("Γιατί (SHAP)", "Why (SHAP)"),
                 tr("Προτεραιότητα και σενάρια", "Priority and scenarios"), tr("Κόστος και στρατηγικές", "Cost and strategies"),
                 tr("Σχετικά", "About")]
    if kiosk:
        render_hmi()
        tab_st = tab_shap = tab_prio = tab_cost = tab_about = None
    else:
        tab_hmi, tab_st, tab_shap, tab_prio, tab_cost, tab_about = st.tabs(tab_names)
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
            fig.add_trace(go.Scatter(x=past["cycle"], y=true_series, name=tr("Πραγματική RUL", "True RUL"), line=dict(color="#64748B", width=1.5)))
            fig.add_trace(go.Scatter(x=past["cycle"], y=past["pred_smooth"], name=tr("Εκτίμηση (εξομαλυμένη)", "Estimate (smoothed)"),
                                     line=dict(color="#3B82F6", width=2.5)))
            fig.add_hline(y=theta, line_dash="dash", line_color="#EF4444", line_width=1, annotation_text=tr("κατώφλι θ", "threshold θ"))
            fig.update_layout(title=tr(f"{sn(focus)} (κινητήρας {fs['unit']}): υπολειπόμενη ωφέλιμη ζωή (RUL)",
                                       f"{sn(focus)} (engine {fs['unit']}): remaining useful life (RUL)"),
                              xaxis_title=tr("Κύκλος του κινητήρα", "Engine cycle"), yaxis_title=tr("RUL (κύκλοι)", "RUL (cycles)"))
            fig.update_xaxes(range=[1, n])
            fig.update_yaxes(range=[0, 135])
            with a:
                show(fig, 380)
            chosen = b.multiselect(tr("Αισθητήρες", "Sensors"), [f for f in features if f.startswith("s")], default=DEFAULT_SENSORS)
            fig2 = go.Figure()
            for i, s_ in enumerate(chosen):
                fig2.add_trace(go.Scatter(x=past["cycle"], y=(past[s_] - lo[s_]) / (hi[s_] - lo[s_] + 1e-9), name=s_,
                                          line=dict(color=SENSOR_COLORS[i % len(SENSOR_COLORS)], width=1.5)))
            fig2.update_layout(title=tr("Αισθητήρες (κανονικοποιημένοι με την περιοχή τιμών της εκπαίδευσης)",
                                        "Sensors (normalized with the training value range)"),
                               xaxis_title=tr("Κύκλος του κινητήρα", "Engine cycle"), yaxis_title=tr("Τιμή (0 έως 1)", "Value (0 to 1)"))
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
            pred_now = model.predict(X_row)[0]
            fig3.update_layout(title=tr(f"{sn(focus)}: πώς προκύπτει η πρόβλεψη του κύκλου {fs['cycle']}: μέση πρόβλεψη {base:.0f} → {pred_now:.0f}",
                                        f"{sn(focus)}: how the prediction for cycle {fs['cycle']} is built: average prediction {base:.0f} → {pred_now:.0f}"),
                               xaxis_title=tr("Συνεισφορά στην πρόβλεψη (κύκλοι)", "Contribution to the prediction (cycles)"))
            show(fig3, 430)
            st.caption(tr("Κόκκινο: ο αισθητήρας μειώνει την εκτιμώμενη RUL (δείχνει φθορά). Μπλε: την αυξάνει. "
                          "Οι τιμές SHAP αφορούν την ακατέργαστη πρόβλεψη του τρέχοντος κύκλου, πριν την εξομάλυνση.",
                          "Red: the sensor lowers the estimated RUL (shows wear). Blue: raises it. "
                          "SHAP values refer to the raw prediction of the current cycle, before smoothing."))

    # ---------------- Προτεραιότητα και σενάρια ----------------
    if tab_prio is not None:
        with tab_prio:
            section(tr("Σειρά συντήρησης", "Maintenance order"))
            st.caption(tr("Πρώτα οι σταθμοί σε συναγερμό, μετά σε προειδοποίηση. Μέσα στην ίδια κατάσταση προηγείται ο σταθμός "
                          "όπου μια βλάβη θα κόστιζε περισσότερο στη γραμμή.",
                          "Stations in alarm come first, then in warning. Within the same state, the station where a failure would "
                          "cost the line more comes first."))
            df = pd.DataFrame([{
                tr("Σειρά", "Rank"): i + 1, tr("Σταθμός", "Station"): sn(r["s"]), tr("Κατάσταση", "State"): lvl(r["st"]["level"]),
                tr("Εκτιμώμενη RUL", "Estimated RUL"): round(r["st"]["est"]),
                tr("Κόστος συντήρησης (€)", "Maintenance cost (€)"): round(cfg["cost_m"][r["s"]]),
                tr("Κόστος βλάβης (€)", "Failure cost (€)"): round(cfg["cost_f"][r["s"]]),
                tr("Εξοικονόμηση αν συντηρηθεί (€)", "Saving if maintained (€)"): round(r["saving"]),
            } for i, r in enumerate(ranking)])
            st.dataframe(df, hide_index=True, width="stretch")

            section(tr("Εντολές εργασίας", "Work orders"))
            st.caption(tr("Η εντολή σταματά τον σταθμό για τη διάρκεια της συντήρησης, η γραμμή παίρνει την επίπτωση και η "
                          "μηχανή ξαναρχίζει σαν καινούργια. Η εντολή δεν αποστέλλεται πουθενά, είναι προσομοίωση.",
                          "The order stops the station for the duration of the maintenance, the line takes the impact and the "
                          "machine restarts as new. The order is not sent anywhere: it is a simulation."))
            cols = st.columns(4)
            for col, s_ in zip(cols, STATIONS):
                sd = states[s_]
                down = sd["level"] in DOWN
                with col:
                    st.caption(f"**{sn(s_)}**" + (f" · {lvl(sd['level']).lower()}" if down else ""))
                    if st.button(tr("Εντολή συντήρησης", "Maintenance order"), key=f"btn_wo_{s_}", disabled=down, width="stretch",
                                 help=tr(f"Προγραμματισμένη στάση {cfg['down_maint']} ωρών. Σε πράσινο σταθμό είναι πρόωρη συντήρηση.",
                                         f"Planned stop of {cfg['down_maint']} hours. On a green station it is early maintenance.")):
                        st.session_state.orders = list(orders) + [(s_, T, cfg["down_maint"], "maint")]
                        st.rerun(scope="fragment")
                    if st.button(tr("Προκάλεσε βλάβη", "Cause a failure"), key=f"btn_fail_{s_}", disabled=down, width="stretch",
                                 help=tr(f"Απρογραμμάτιστη στάση {cfg['down_fail']} ωρών με κόστος επισκευής βλάβης.",
                                         f"Unplanned stop of {cfg['down_fail']} hours with failure repair cost.")):
                        st.session_state.orders = list(orders) + [(s_, T, cfg["down_fail"], "fail")]
                        st.rerun(scope="fragment")
            if st.button(tr("Επαναφορά εντολών", "Reset orders"), key="btn_reset_orders", disabled=not orders):
                st.session_state.orders = []
                st.rerun(scope="fragment")
            if orders:
                st.caption(tr("Συμβάντα: ", "Events: ") + "; ".join(
                    tr(f"{'βλάβη' if k == 'fail' else 'συντήρηση'} {sn(s_)} στον χρόνο {t0} ({d} ώρες)",
                       f"{'failure' if k == 'fail' else 'maintenance'} {sn(s_)} at time {t0} ({d} h)") for s_, t0, d, k in orders))
            st.caption(tr("Η συντήρηση δίνεται οποτεδήποτε (ιδανικά σε προειδοποίηση ή συναγερμό: σε πράσινο σταθμό χάνεται "
                          "ωφέλιμη ζωή). Η βλάβη προσομοιώνει απρογραμμάτιστη στάση. Σε πραγματικό εργοστάσιο η εντολή συντήρησης "
                          "θα έφευγε προς το σύστημα συντήρησης (CMMS).",
                          "Maintenance can be ordered at any time (ideally on a warning or alarm: on a green station useful life is "
                          "lost). The failure simulates an unplanned stop. In a real factory the maintenance order would go to the "
                          "maintenance system (CMMS)."))

            section(tr("Σενάριο «τι θα γίνει αν»: πόσο κοστίζει στη γραμμή μια βλάβη, ανάλογα με τον σταθμό και τη διάρκεια",
                       "What-if scenario: how much a failure costs the line, by station and duration"))
            scn_h = st.slider(tr("Διάρκεια στάσης (ώρες)", "Downtime (hours)"), 1, 24, cfg["down_fail"], key="scn_hours")
            scn = line_impact(scn_h)
            c_total = tr("Συνολικό κόστος βλάβης (€)", "Total failure cost (€)")
            scn_df = pd.DataFrame({
                tr("Σταθμός", "Station"): [sn(s) for s in STATIONS],
                tr("Επιπλέον προϊόντα-ώρες", "Extra product-hours"): [round(scn[s], 1) for s in STATIONS],
                tr("Κόστος καθυστέρησης (€)", "Delay cost (€)"): [round(scn[s] * cfg["delay_cost"]) for s in STATIONS],
                tr("Κόστος επισκευής (€)", "Repair cost (€)"): [cfg["repair_fail"]] * 4,
                c_total: [round(scn[s] * cfg["delay_cost"] + cfg["repair_fail"]) for s in STATIONS],
            })
            st.dataframe(scn_df, hide_index=True, width="stretch")
            figb = go.Figure(go.Bar(x=[sn(s) for s in STATIONS], y=scn_df[c_total], marker_color="#EF4444"))
            figb.update_layout(title=tr(f"Κόστος μιας βλάβης {scn_h} ωρών ανά σταθμό", f"Cost of a {scn_h}-hour failure per station"),
                               yaxis_title="€")
            show(figb, 300)
            st.caption(tr("Οι σταθμοί πριν από το στενό σημείο (κοπή) και το ίδιο το στενό σημείο (συναρμολόγηση) κοστίζουν "
                          "πολύ περισσότερο από όσους βρίσκονται μετά (έλεγχος, συσκευασία): μια στάση δημιουργεί ουρά που "
                          "χρειάζεται πολλή ώρα για να αδειάσει.",
                          "Stations before the bottleneck (cutting) and the bottleneck itself (assembly) cost far more than those "
                          "after it (inspection, packaging): a stop creates a queue that takes a long time to clear."))

    # ---------------- Κόστος και στρατηγικές ----------------
    if tab_cost is not None:
        with tab_cost:
            cm, cf = cfg["cost_m"][focus], cfg["cost_f"][focus]
            section(tr(f"Γεγονότα στον σταθμό {sn(focus)} · προσομοίωση SimPy, 20 επαναλήψεις",
                       f"Events at station {sn(focus)} · SimPy simulation, 20 repetitions"))
            ev = pd.DataFrame({
                tr("Ενέργεια", "Action"): [tr("Προγραμματισμένη συντήρηση", "Planned maintenance"), tr("Απρογραμμάτιστη βλάβη", "Unplanned failure")],
                tr("Διάρκεια στάσης (ώρες)", "Downtime (hours)"): [cfg["down_maint"], cfg["down_fail"]],
                tr("Επιπλέον προϊόντα-ώρες στη γραμμή", "Extra product-hours on the line"): [round(cfg["extra_m"][focus], 1), round(cfg["extra_f"][focus], 1)],
                tr("Κόστος καθυστέρησης (€)", "Delay cost (€)"): [round(cfg["extra_m"][focus] * cfg["delay_cost"]),
                                                                   round(cfg["extra_f"][focus] * cfg["delay_cost"])],
                tr("Κόστος επισκευής (€)", "Repair cost (€)"): [cfg["repair_maint"], cfg["repair_fail"]],
                tr("Συνολικό κόστος (€)", "Total cost (€)"): [round(cm), round(cf)],
            })
            st.dataframe(ev, hide_index=True, width="stretch")
            section(tr(f"Σύγκριση στρατηγικών συντήρησης για τον σταθμό {sn(focus)} · ενημερώνεται με τα κόστη, τις διάρκειες στάσης και το θ",
                       f"Maintenance strategy comparison for station {sn(focus)} · updates with the costs, downtimes and θ"))
            summary, thetas, theta_costs = strategy_summary(cm, cf, theta)
            st.dataframe(summary, hide_index=True, width="stretch")
            fig5 = go.Figure(go.Scatter(x=thetas, y=theta_costs, mode="lines", line=dict(color="#3B82F6", width=2.5)))
            fig5.add_vline(x=theta, line_dash="dash", line_color="#94A3B8", annotation_text=tr("το θ σου", "your θ"))
            fig5.update_layout(title=tr("Κόστος της προβλεπτικής στρατηγικής ανάλογα με το κατώφλι θ",
                                        "Cost of the predictive strategy by threshold θ"),
                               xaxis_title=tr("Κατώφλι θ (κύκλοι RUL)", "Threshold θ (RUL cycles)"),
                               yaxis_title=tr("€ ανά ώρα λειτουργίας", "€ per operating hour"))
            show(fig5, 320)
            st.caption(tr("Μικρό θ: η συντήρηση γίνεται αργά και κάποιες μηχανές χαλούν πριν. Μεγάλο θ: συντηρούμε πολύ νωρίς "
                          "και χάνουμε ωφέλιμη ζωή. Τα νούμερα προκύπτουν από τις προβλέψεις εκτός δείγματος των 100 κινητήρων "
                          "εκπαίδευσης (notebook 03).",
                          "Small θ: maintenance is late and some machines fail first. Large θ: we maintain too early and lose "
                          "useful life. The figures come from the out-of-sample predictions of the 100 training engines (notebook 03)."))

    # ---------------- Σχετικά ----------------
    if tab_about is not None:
        with tab_about:
            st.markdown(ABOUT[LANG])

    if st.session_state.play:
        time.sleep(SPEEDS[speed][2])
        st.session_state.advance = True
        try:
            st.rerun(scope="fragment")
        except StreamlitAPIException:  # το πρώτο πέρασμα μετά από κουμπί της κεφαλίδας (π.χ. DEMO) δεν είναι fragment rerun
            st.rerun()


live_view(cfg)
