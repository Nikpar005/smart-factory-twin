# Smart Factory Twin

Πρωτότυπο **predictive & prescriptive digital twin** μιας μικρής γραμμής παραγωγής
(εξαμηνιαία εργασία, μάθημα Digital Twin, ΕΚΠΑ).

Το twin εκτιμά την υπολειπόμενη ωφέλιμη ζωή (RUL) μιας μηχανής από δεδομένα αισθητήρων,
προσομοιώνει τη γραμμή παραγωγής (SimPy) και συγκρίνει στρατηγικές συντήρησης ως προς το κόστος,
συνδυάζοντας το μοντέλο RUL με την επίπτωση μιας διακοπής στη γραμμή.

## Δεδομένα

NASA C-MAPSS, υποσύνολο **FD001** (100 προσομοιωμένοι κινητήρες turbofan, 21 αισθητήρες).
Τα αρχεία `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` βρίσκονται στο `data/raw/`.

> Τα δεδομένα είναι προσομοίωση και ηχογραφημένα. Η «ζωντανή» ροή είναι αναπαραγωγή τους.
> Τα κόστη και οι χρόνοι επεξεργασίας της γραμμής είναι παραδοχές, όχι μετρήσεις.

## Notebooks (Google Colab)

| Notebook | Περιεχόμενο | Colab |
| --- | --- | --- |
| `01_baseline_rul.ipynb` | Εκτίμηση RUL με random forest (baseline) | [Άνοιγμα](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/01_baseline_rul.ipynb) |
| `02_line_simulation.ipynb` | Προσομοίωση γραμμής 4 σταθμών, σημείο συμφόρησης, σενάρια | [Άνοιγμα](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/02_line_simulation.ipynb) |
| `03_maintenance_strategies.ipynb` | Ενοποίηση RUL και προσομοίωσης, σύγκριση στρατηγικών συντήρησης | [Άνοιγμα](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/03_maintenance_strategies.ipynb) |
| `04_lstm_rul.ipynb` | Εκτίμηση RUL με LSTM (PyTorch), σύγκριση με random forest και επίδραση στο κόστος | [Άνοιγμα](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/04_lstm_rul.ipynb) |
| `05_shap_explainability.ipynb` | Ερμηνευσιμότητα του μοντέλου RUL με SHAP και σύγκριση με LIME | [Άνοιγμα](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/05_shap_explainability.ipynb) |

## Dashboard (το ψηφιακό δίδυμο)

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Αναπαράγει τα δεδομένα ενός κινητήρα κύκλο προς κύκλο και σε κάθε κύκλο εκτιμά την RUL, εξηγεί την εκτίμηση (SHAP),
προσομοιώνει την επίπτωση μιας στάσης στη γραμμή παραγωγής (SimPy) και προτείνει απόφαση συντήρησης με το κόστος της.
Τα κόστη και τα κατώφλια ρυθμίζονται από την πλευρική στήλη.

Χειρισμός: ο χρόνος κινείται με το slider ή με «Αναπαραγωγή», οι εντολές συντήρησης και οι βλάβες δίνονται από την καρτέλα
«Προτεραιότητα και σενάρια», το κουμπί **▶ DEMO** τρέχει αυτόματα ένα σενάριο παρουσίασης (προειδοποίηση, συντήρηση, «δεν
χάλασε τίποτα», τυχαία βλάβη για σύγκριση), ο διακόπτης **ΕΛ / EN** αλλάζει γλώσσα και ο «Πλήρης οθόνη HMI» δείχνει μόνο την
οθόνη του χειριστή. Η εφαρμογή είναι προσομοίωση, δεν συνδέεται με φυσικές μηχανές.

## Ζωντανός twin (κλειστός βρόχος)

```bash
pip install -r requirements.txt
python src/run_live.py            # εργοστάσιο (plant) + twin, 1 ώρα προσομοίωσης ανά δευτερόλεπτο
cd docs && python -m http.server 8000   # σε δεύτερο τερματικό, μετά http://localhost:8000/?mode=L
```

Το `src/live_plant.py` είναι η «φυσική οντότητα»: παράγει ζωντανά δεδομένα αισθητήρων για 4 σταθμούς, με φθορά και
τυχαίες βλάβες, και δέχεται εντολές. Το `src/live_twin.py` δέχεται τη ροή, εκτιμά RUL με διάστημα εμπιστοσύνης,
ενημερώνει το μοντέλο γραμμής (SimPy), προτείνει ή στέλνει εντολές συντήρησης πίσω στο εργοστάσιο και κρατά το
κόστος. Οι οθόνες (3D, κουμπί **● Live**) συνδέονται με websocket. Με τον αυτόματο πιλότο κλειστό, οι μηχανές χαλάνε.

## Εκτέλεση των πειραμάτων τοπικά

```bash
pip install -r requirements.txt
cd src
python baseline.py        # random forest baseline + γραφήματα στο reports/figures
```

## Δομή

```
data/raw/        αρχεία C-MAPSS
src/data.py      φόρτωση, υπολογισμός RUL (cap 125), επιλογή αισθητήρων
src/baseline.py  random forest baseline, RMSE και NASA score
src/line_sim.py  προσομοίωση γραμμής παραγωγής (SimPy) με γεγονός διακοπής
src/make_oof.py  προβλέψεις RUL εκτός δείγματος για τη σύγκριση στρατηγικών του dashboard (data/processed/oof_rul.csv)
app/             dashboard Streamlit
notebooks/       notebooks της εργασίας
reports/figures/ γραφήματα για την αναφορά
```

## Πρόοδος

- [x] Φόρτωση δεδομένων και RUL
- [x] Baseline random forest
- [x] Προσομοίωση γραμμής (SimPy)
- [x] Απόφαση συντήρησης και σύγκριση στρατηγικών
- [x] LSTM
- [x] SHAP
- [x] Dashboard (Streamlit)
- [ ] Αναφορά και παρουσίαση
- [x] 3D στο πρόγραμμα περιήγησης: περπάτημα, άνθρωποι, VR μάσκας, έλεγχος με το χέρι (κάμερα)
- [ ] Αναφορά και παρουσίαση (συνέχεια)

## Αποτελέσματα

| Μοντέλο RUL | RMSE (test) | NASA score |
| --- | --- | --- |
| Random forest (baseline) | 17,0 | 808 |
| LSTM (σύνολο 5 δικτύων) | 13,0 | 301 |

| Στρατηγική συντήρησης | Κόστος (€ ανά ώρα λειτουργίας) | Μείωση σε σχέση με τη συντήρηση μετά τη βλάβη |
| --- | --- | --- |
| Μετά τη βλάβη | 52,7 | 0% |
| Προληπτική (K = 120 ώρες) | 8,5 | 84% |
| Προβλεπτική (θ = 11 κύκλοι) | 5,1 | 90% |
| Ιδανική (άνω όριο) | 5,0 | 91% |

Με το LSTM το κόστος της προβλεπτικής στρατηγικής παραμένει περίπου 5,2 €/ώρα (notebook 04): η καλύτερη ακρίβεια δεν αλλάζει το οικονομικό αποτέλεσμα.

Με το SHAP, ο αισθητήρας s11 καθορίζει κυρίως την εκτίμηση RUL του random forest (notebook 05), και η LIME είναι λιγότερο σταθερή από το SHAP.

Τα κόστη προκύπτουν από παραδοχές (βλ. notebook 03, ενότητα 2).


## 3D εμπειρία: χωρίς internet, χειριστήριο PS4, RTX

- **Χωρίς internet:** τρέξε `start_offline.bat` (Windows) ή `./start_offline.sh`. Χρειάζεται μόνο Python. Όλα (γραμματοσειρές, MediaPipe, δεδομένα) είναι τοπικά. Στο GitHub Pages, η πρώτη επίσκεψη αποθηκεύει τα πάντα (PWA) και μετά ανοίγει και χωρίς δίκτυο· στο Chrome μπορείς να την «Εγκαταστήσεις» ως εφαρμογή.
- **Μετά από αλλαγή στο docs/:** `python tools/make_sw.py`.
- **Χειριστήριο PS4:** πάτα Touchpad ή το πλήκτρο H για τον οδηγό κουμπιών. Δόνηση στη βλάβη, ρυθμίσεις νεκρής ζώνης και ευαισθησίας στο ⚙.
- **RTX:** το προφίλ «RTX (μέγιστο)» (ή `?q=rtx`) ενεργοποιείται αυτόματα όταν ανιχνευτεί κάρτα RTX 20/30/40/50, RX 6600+ κ.ά. Η «Δυναμική ανάλυση» κρατάει τα 60 FPS.
