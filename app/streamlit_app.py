"""Smart Factory Twin: dashboard του ψηφιακού διδύμου.

Αναπαράγει τα δεδομένα ενός κινητήρα κύκλο προς κύκλο, σαν να έρχονταν ζωντανά, και σε κάθε κύκλο:
εκτιμά την RUL, εξηγεί την εκτίμηση (SHAP), προσομοιώνει την επίπτωση μιας στάσης στη γραμμή παραγωγής
και προτείνει απόφαση συντήρησης με το κόστος της.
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
from line_sim import extra_product_hours  # noqa: E402

st.set_page_config(page_title="Smart Factory Twin", page_icon="🏭", layout="wide")

DEFAULT_SENSORS = ["s11", "s4", "s12", "s7", "s9"]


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


@st.cache_data(show_spinner="Προσομοίωση της γραμμής...")
def line_impact(downtime_h):
    return extra_product_hours(downtime_h)


test, rul_final, features, model, explainer, lo, hi = load_model()

# ---------------- Πλευρική στήλη ----------------
st.sidebar.title("Smart Factory Twin")
units = sorted(test["unit"].unique())
qp_unit = int(st.query_params.get("unit", 34))
unit = st.sidebar.selectbox("Κινητήρας (test)", units, index=units.index(qp_unit) if qp_unit in units else 33)
eng = test[test["unit"] == unit].reset_index(drop=True)
last_cycle = len(eng)

if "cycle" not in st.session_state or st.session_state.get("unit") != unit:
    st.session_state.cycle = min(int(st.query_params.get("cycle", 30)), last_cycle)
    st.session_state.unit = unit
    st.session_state.play = False

# Η προώθηση του κύκλου γίνεται ΠΡΙΝ δημιουργηθούν τα widgets (το Streamlit δεν επιτρέπει αλλαγή μετά)
if st.session_state.pop("advance", False):
    if st.session_state.cycle < last_cycle:
        st.session_state.cycle += 1
    else:
        st.session_state.play = False

st.sidebar.slider("Τρέχων κύκλος", 1, last_cycle, key="cycle")
st.sidebar.toggle("Αναπαραγωγή «ζωντανά»", key="play")
speed = st.sidebar.select_slider("Ταχύτητα", options=["αργά", "κανονικά", "γρήγορα"], value="κανονικά")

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

# ---------------- Υπολογισμοί ----------------
t = st.session_state.cycle
row = eng.iloc[t - 1]
true_rul = min(int(rul_final[unit]) + (last_cycle - t), RUL_CAP)
est = float(row["pred_smooth"])

extra_m, _ = line_impact(down_maint)
extra_f, _ = line_impact(down_fail)
cost_m = extra_m * delay_cost + repair_maint
cost_f = extra_f * delay_cost + repair_fail

maintain = est <= theta

# ---------------- Κεφαλίδα ----------------
st.title("Smart Factory Twin")
st.caption("Προβλεπτικό και συνταγογραφικό ψηφιακό δίδυμο μιας μηχανής και της γραμμής παραγωγής της. "
           "Τα δεδομένα είναι NASA C-MAPSS (προσομοίωση) και αναπαράγονται κύκλο προς κύκλο.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Κύκλος λειτουργίας", f"{t} / {last_cycle}")
k2.metric("Εκτιμώμενη RUL", f"{est:.0f} κύκλοι")
k3.metric("Πραγματική RUL", f"{true_rul} κύκλοι", help="Γνωστή μόνο επειδή τα δεδομένα είναι ιστορικά. Σε πραγματική "
          "λειτουργία δεν θα ήταν διαθέσιμη. Έχει άνω όριο 125.")
k4.metric("Σφάλμα εκτίμησης", f"{est - true_rul:+.0f} κύκλοι")

if maintain:
    st.error(f"**Σύσταση: προγραμματισμένη συντήρηση τώρα.** Η εκτίμηση RUL ({est:.0f}) είναι κάτω από το κατώφλι ({theta}). "
             f"Κόστος συντήρησης {cost_m:,.0f} € αντί για {cost_f:,.0f} € σε περίπτωση βλάβης "
             f"(εξοικονόμηση {cost_f - cost_m:,.0f} €).".replace(",", "."))
else:
    st.success(f"**Σύσταση: συνέχιση λειτουργίας.** Η εκτίμηση RUL ({est:.0f}) είναι πάνω από το κατώφλι ({theta}).")

tab1, tab2, tab3, tab4 = st.tabs(["Κατάσταση μηχανής", "Γιατί (SHAP)", "Γραμμή παραγωγής και κόστος", "Σχετικά"])

# ---------------- Καρτέλα 1 ----------------
with tab1:
    c1, c2 = st.columns(2)
    past = eng.iloc[:t]
    true_series = [min(int(rul_final[unit]) + (last_cycle - c), RUL_CAP) for c in past["cycle"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=past["cycle"], y=true_series, name="Πραγματική RUL", line=dict(color="#6b7280")))
    fig.add_trace(go.Scatter(x=past["cycle"], y=past["pred_smooth"], name="Εκτίμηση (εξομαλυμένη)",
                             line=dict(color="#2563eb", width=3)))
    fig.add_hline(y=theta, line_dash="dash", line_color="#dc2626", annotation_text="κατώφλι θ")
    fig.update_layout(title="Υπολειπόμενη ωφέλιμη ζωή (RUL)", xaxis_title="Κύκλος", yaxis_title="RUL (κύκλοι)",
                      xaxis_range=[1, last_cycle], yaxis_range=[0, 135], height=380, margin=dict(t=50, b=30),
                      legend=dict(orientation="h", y=-0.2))
    c1.plotly_chart(fig, width="stretch")

    chosen = c2.multiselect("Αισθητήρες", [f for f in features if f.startswith("s")], default=DEFAULT_SENSORS)
    fig2 = go.Figure()
    for s in chosen:
        norm = (past[s] - lo[s]) / (hi[s] - lo[s] + 1e-9)
        fig2.add_trace(go.Scatter(x=past["cycle"], y=norm, name=s))
    fig2.update_layout(title="Αισθητήρες (κανονικοποιημένοι με την περιοχή τιμών της εκπαίδευσης)", xaxis_title="Κύκλος",
                       yaxis_title="Τιμή (0 έως 1)", xaxis_range=[1, last_cycle], height=380,
                       margin=dict(t=50, b=30), legend=dict(orientation="h", y=-0.2))
    c2.plotly_chart(fig2, width="stretch")

# ---------------- Καρτέλα 2 ----------------
with tab2:
    X_row = eng[features].iloc[[t - 1]]
    sv = explainer.shap_values(X_row)[0]
    base = float(np.ravel(explainer.expected_value)[0])
    top = pd.Series(sv, index=features).reindex(pd.Series(sv, index=features).abs().sort_values(ascending=False).index).head(8)
    colors = ["#dc2626" if v < 0 else "#2563eb" for v in top.values]
    fig3 = go.Figure(go.Bar(x=top.values[::-1], y=[f"{f} = {X_row[f].iloc[0]:.2f}" for f in top.index[::-1]],
                            orientation="h", marker_color=colors[::-1]))
    fig3.update_layout(title=f"Πώς προκύπτει η πρόβλεψη του κύκλου {t}: μέση πρόβλεψη {base:.0f} → {model.predict(X_row)[0]:.0f}",
                       xaxis_title="Συνεισφορά στην πρόβλεψη (κύκλοι)", height=420, margin=dict(t=60, b=30))
    st.plotly_chart(fig3, width="stretch")
    st.caption("Κόκκινο: ο αισθητήρας μειώνει την εκτιμώμενη RUL (δείχνει φθορά). Μπλε: την αυξάνει. "
               "Οι τιμές SHAP αφορούν την ακατέργαστη πρόβλεψη του τρέχοντος κύκλου, πριν την εξομάλυνση.")

# ---------------- Καρτέλα 3 ----------------
with tab3:
    df = pd.DataFrame({
        "Ενέργεια": ["Προγραμματισμένη συντήρηση", "Απρογραμμάτιστη βλάβη"],
        "Διάρκεια στάσης (ώρες)": [down_maint, down_fail],
        "Επιπλέον προϊόντα-ώρες στη γραμμή": [round(extra_m, 1), round(extra_f, 1)],
        "Κόστος καθυστέρησης (€)": [round(extra_m * delay_cost), round(extra_f * delay_cost)],
        "Κόστος επισκευής (€)": [repair_maint, repair_fail],
        "Συνολικό κόστος (€)": [round(cost_m), round(cost_f)],
    })
    st.markdown("**Επίπτωση μιας στάσης του σταθμού συναρμολόγησης** (προσομοίωση SimPy, 20 επαναλήψεις)")
    st.dataframe(df, hide_index=True, width="stretch")
    fig4 = go.Figure(go.Bar(x=df["Ενέργεια"], y=df["Συνολικό κόστος (€)"], marker_color=["#2563eb", "#dc2626"]))
    fig4.update_layout(title="Κόστος ανά γεγονός", yaxis_title="€", height=300, margin=dict(t=50, b=30))
    st.plotly_chart(fig4, width="stretch")

    st.markdown("**Σύγκριση στρατηγικών συντήρησης** (αποτέλεσμα του notebook 03 με τις προεπιλεγμένες παραδοχές)")
    st.dataframe(pd.DataFrame({
        "Στρατηγική": ["Μετά τη βλάβη", "Προληπτική (K = 120 ώρες)", "Προβλεπτική (θ = 11)", "Ιδανική (άνω όριο)"],
        "Κόστος (€ ανά ώρα λειτουργίας)": [52.7, 8.5, 5.1, 5.0],
        "Μείωση σε σχέση με «μετά τη βλάβη»": ["0%", "84%", "90%", "91%"],
    }), hide_index=True, width="stretch")

# ---------------- Καρτέλα 4 ----------------
with tab4:
    st.markdown("""
**Τι είναι αυτό το twin.** Ένα εικονικό αντίγραφο μιας μηχανής και της γραμμής παραγωγής της, που σε κάθε κύκλο
δέχεται μετρήσεις, ενημερώνει την εκτίμηση για την κατάστασή της, προσομοιώνει τις συνέπειες μιας στάσης και
προτείνει απόφαση.

| Συνιστώσα | Τι κάνει |
|---|---|
| Μοντέλο μηχανής | Random forest εκτιμά την RUL από τους αισθητήρες (notebooks 01 και 04) |
| Μοντέλο διεργασίας | Προσομοίωση SimPy της γραμμής 4 σταθμών (notebooks 02 και 03) |
| Απόφαση | Συντήρηση όταν η εκτίμηση πέσει κάτω από το θ, με σύγκριση κόστους (notebook 03) |
| Εξήγηση | Τιμές SHAP (notebook 05) |

**Περιορισμοί.**
- Δεν υπάρχει πραγματική μηχανή: τα δεδομένα NASA C-MAPSS είναι προσομοίωση και η «ζωντανή» ροή είναι αναπαραγωγή τους.
  Η απόφαση δεν επιστρέφει σε φυσικό σύστημα.
- Τα κόστη, οι χρόνοι επεξεργασίας και οι διάρκειες στάσης είναι παραδοχές.
- Το dashboard χρησιμοποιεί το random forest. Το LSTM του notebook 04 είναι ακριβέστερο στην εκτίμηση, αλλά στο
  κόστος συντήρησης δεν έδωσε ουσιαστική διαφορά.
- Η πραγματική RUL φαίνεται μόνο επειδή τα δεδομένα είναι ιστορικά.
""")

# ---------------- Αναπαραγωγή ----------------
if st.session_state.play:
    time.sleep({"αργά": 0.6, "κανονικά": 0.25, "γρήγορα": 0.05}[speed])
    st.session_state.advance = True
    st.rerun()
