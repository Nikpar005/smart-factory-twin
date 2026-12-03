# Smart Factory Twin

Πρωτότυπο **predictive & prescriptive digital twin** μιας μικρής γραμμής παραγωγής
(εξαμηνιαία εργασία, μάθημα Digital Twin, ΕΚΠΑ).

Το twin προβλέπει πόσο ζωή απομένει (RUL) σε μια μηχανή από δεδομένα αισθητήρων,
εξηγεί την πρόβλεψη με SHAP, και δοκιμάζει σε προσομοίωση γραμμής (SimPy) πότε
συμφέρει η συντήρηση σε σχέση με την απρόσμενη βλάβη.

## Δεδομένα

NASA C-MAPSS, υποσύνολο **FD001** (100 προσομοιωμένοι κινητήρες turbofan, 21 αισθητήρες).
Τα αρχεία `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` βρίσκονται στο `data/raw/`.

> Τα δεδομένα είναι προσομοίωση και ηχογραφημένα. Η «ζωντανή» ροή είναι αναπαραγωγή τους.

## Εκτέλεση

```bash
pip install -r requirements.txt
cd src
python baseline.py        # random forest baseline + γραφήματα στο reports/figures
```

## Εκτέλεση στο Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/01_baseline_rul.ipynb)

1. `notebooks/01_baseline_rul.ipynb`: baseline πρόβλεψης RUL (φόρτωση δεδομένων, υπολογισμός RUL,
   επιλογή αισθητήρων, εκπαίδευση και δοκιμή).
2. `notebooks/02_line_simulation.ipynb`: προσομοίωση της γραμμής παραγωγής με SimPy
   ([άνοιγμα στο Colab](https://colab.research.google.com/github/Nikpar005/smart-factory-twin/blob/main/notebooks/02_line_simulation.ipynb)).

## Δομή

```
data/raw/        αρχεία C-MAPSS
src/data.py      φόρτωση, υπολογισμός RUL (cap 125), επιλογή αισθητήρων
src/baseline.py  random forest baseline, RMSE και NASA score
notebooks/       notebook για Colab με εξηγήσεις βήμα-βήμα
reports/figures/ γραφήματα για την αναφορά
```

## Πρόοδος

- [x] Φόρτωση δεδομένων και RUL
- [x] Baseline random forest
- [x] Προσομοίωση γραμμής (SimPy), πρώτη εκδοχή
- [ ] LSTM / 1D-CNN
- [ ] SHAP
- [ ] Απόφαση συντήρησης και σύγκριση σεναρίων
- [ ] Dashboard (Streamlit)
- [ ] Αναφορά και παρουσίαση
- [ ] Προαιρετικά: VR και έλεγχος με το χέρι

## Αποτελέσματα

| Μοντέλο | RMSE (test) | NASA score |
| --- | --- | --- |
| Random forest (baseline) | 17,0 | 808 |
