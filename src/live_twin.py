"""Ο ψηφιακός δίδυμος σε πραγματικό χρόνο.

Συνδέεται στο εικονικό εργοστάσιο (live_plant.py), δέχεται τις μετρήσεις αισθητήρων και:
  1. εκτιμά την RUL κάθε σταθμού (random forest + εξομάλυνση + διάστημα εμπιστοσύνης από τα δέντρα),
  2. ενημερώνει το μοντέλο της γραμμής (SimPy) με τις στάσεις που παρατηρήθηκαν,
  3. αποφασίζει (προβλεπτικά και συνταγογραφικά) πότε χρειάζεται συντήρηση,
  4. στέλνει εντολή πίσω στο εργοστάσιο (κλειστός βρόχος) όταν είναι σε αυτόματο πιλότο,
  5. τηρεί λογιστικό κόστους και εξυπηρετεί τις οθόνες (3D, dashboard) μέσω websocket.

Εκτέλεση:  python src/live_twin.py [--plant ws://127.0.0.1:8764] [--port 8765]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import shap
import websockets
from sklearn.ensemble import RandomForestRegressor
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RUL_CAP, load_train, useful_features  # noqa: E402
from line_sim import STATIONS, extra_all_stations, simulate_line  # noqa: E402

THETA, WARN_MARGIN = 11, 20
DOWN_M, DOWN_F = 2, 8
REPAIR_M, REPAIR_F, DELAY = 500, 3000, 4.0
CONFIRM = 2  # διαδοχικές ώρες προειδοποίησης πριν δοθεί εντολή (όπως στο demo)


def level_of(est):
    return "alarm" if est <= THETA else "warn" if est <= THETA + WARN_MARGIN else "ok"


class Twin:
    def __init__(self):
        print("[twin] εκπαίδευση random forest…", flush=True)
        train = load_train()
        self.feat = useful_features(train)
        self.rf = RandomForestRegressor(n_estimators=120, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(train[self.feat], train["RUL"])
        self.expl = shap.TreeExplainer(self.rf)
        self.params = dict(repair_m=REPAIR_M, repair_f=REPAIR_F, delay=DELAY, down_m=DOWN_M, down_f=DOWN_F)
        self.extra = self._load_extra()
        self.set_params({})
        self.autopilot = True
        self.reset()

    def _load_extra(self):
        f = Path(__file__).resolve().parents[1] / "docs" / "data.json"
        try:
            return {s: {int(h): v for h, v in d.items()} for s, d in json.loads(f.read_text(encoding="utf-8"))["extra"].items()}
        except Exception:
            return {s: {} for s in STATIONS}

    def _extra(self, s, h):
        if h not in self.extra[s]:
            for st, (v, _) in extra_all_stations(h, n=6).items():
                self.extra[st][h] = v
        return self.extra[s][h]

    def set_params(self, p):
        for k in self.params:
            if k in p:
                self.params[k] = float(p[k]) if k in ("repair_m", "repair_f", "delay") else int(p[k])
        P = self.params
        self.cost_m = {s: P["repair_m"] + self._extra(s, P["down_m"]) * P["delay"] for s in STATIONS}
        self.cost_f = {s: P["repair_f"] + self._extra(s, P["down_f"]) * P["delay"] for s in STATIONS}

    def reset(self):
        self.t = 0
        self.shap = {s: None for s in STATIONS}
        self.row = {s: None for s in STATIONS}
        self.preds = {s: [] for s in STATIONS}
        self.est = {s: None for s in STATIONS}
        self.band = {s: (None, None) for s in STATIONS}
        self.status = {s: "running" for s in STATIONS}
        self.cycle = {s: 0 for s in STATIONS}
        self.unit = {s: None for s in STATIONS}
        self.truth = {s: None for s in STATIONS}
        self.warn_count = {s: 0 for s in STATIONS}
        self.sent = {s: False for s in STATIONS}
        self.stops = []  # (σταθμός, ώρα, διάρκεια, είδος)
        self.log = []
        self.totals = dict(maint=0.0, fail=0.0, saved=0.0, n_maint=0, n_fail=0, n_prevented=0)
        self.hist = {s: [] for s in STATIONS}
        self.wip_hist, self.q_hist = [], {s: [] for s in STATIONS}

    # --- εκτίμηση ---
    def _predict(self, rows):
        X = np.asarray(rows, dtype=np.float32)
        per_tree = np.stack([t.predict(X) for t in self.rf.estimators_])
        return per_tree.mean(0), per_tree.std(0)

    def ingest_history(self, history):
        for s, rows in history.items():
            if rows:
                p, _ = self._predict(rows)
                self.preds[s] = list(p)

    def ingest(self, msg):
        self.t = msg["t"]
        running = [s for s in STATIONS if msg["readings"][s]["status"] == "running"]
        if running:
            p, sd = self._predict([msg["readings"][s]["sensors"] for s in running])
        for s in STATIONS:
            r = msg["readings"][s]
            if r["status"] == "down":
                self.status[s] = r["kind"]
                continue
            self.status[s] = "running"
            k = running.index(s)
            self.preds[s].append(float(p[k]))
            est = float(np.mean(self.preds[s][-5:]))
            self.est[s] = min(RUL_CAP, max(0.0, est))
            self.band[s] = (max(0.0, est - 1.64 * float(sd[k])), min(RUL_CAP, est + 1.64 * float(sd[k])))
            self.cycle[s], self.unit[s], self.truth[s] = r["cycle"], r["unit"], r["truth"]
            if self.est[s] <= THETA + WARN_MARGIN:
                sv = self.expl.shap_values(np.asarray([r["sensors"]]))[0]
                top = sorted(zip(self.feat, sv, r["sensors"]), key=lambda x: -abs(x[1]))[:3]
                self.shap[s] = [dict(sensor=f, value=round(float(v), 2), shap=round(float(sh), 1)) for f, sh, v in top]
            else:
                self.shap[s] = None
        # γεγονότα
        new_events = []
        for ev in msg["events"]:
            s = ev["station"]
            if ev["type"] == "restart":
                self.preds[s], self.warn_count[s], self.sent[s] = [], 0, False
                self.est[s] = None
            elif ev["type"] in ("maintenance", "failure", "random_failure"):
                self._book(ev)
            new_events.append(ev)
        # απόφαση
        recs = []
        for s in STATIONS:
            if self.status[s] != "running" or self.est[s] is None:
                self.warn_count[s] = 0
                continue
            lvl = level_of(self.est[s])
            self.warn_count[s] = self.warn_count[s] + 1 if lvl != "ok" else 0
            due = (lvl == "alarm" and self.warn_count[s] >= 1) or self.warn_count[s] >= CONFIRM
            if due and not self.sent[s]:
                recs.append(dict(station=s, level=lvl, est=round(self.est[s], 1), save_if_failed=round(self.cost_f[s] - self.cost_m[s]), cost_m=round(self.cost_m[s]), cost_f=round(self.cost_f[s])))
        orders = []
        if self.autopilot:
            for r in recs:
                self.sent[r["station"]] = True
                orders.append(r["station"])
        return new_events, recs, orders

    def _book(self, ev):
        s, t0 = ev["station"], ev["t"]
        if ev["type"] == "maintenance":
            self.stops.append((s, t0, self.params["down_m"], "maint"))
            c = self.cost_m[s]
            prevented = ev["true_rul"] < RUL_CAP
            saved = (self.cost_f[s] - c) if prevented else 0.0
            self.totals.update(maint=self.totals["maint"] + c, saved=self.totals["saved"] + saved, n_maint=self.totals["n_maint"] + 1, n_prevented=self.totals["n_prevented"] + int(prevented))
            ev.update(cost=round(c), prevented=prevented, saved=round(saved))
        else:
            self.stops.append((s, t0, self.params["down_f"], "fail"))
            c = self.cost_f[s]
            self.totals.update(fail=self.totals["fail"] + c, n_fail=self.totals["n_fail"] + 1)
            ev.update(cost=round(c))
        self.log.append(ev)

    def line_model(self):
        sim = simulate_line([(s, t0, d) for s, t0, d, _ in self.stops], max(1, self.t), seed=0)
        return float(sim["wip"][-1]), {s: float(sim["queues"][s][-1]) for s in STATIONS}

    def snapshot(self, wip, queues, new_events, recs):
        for s in STATIONS:
            self.hist[s].append([None if self.est[s] is None else round(self.est[s], 1), self.status[s] if self.status[s] != "running" else (level_of(self.est[s]) if self.est[s] is not None else "ok"), self.cycle[s]])
            self.q_hist[s].append(round(queues[s], 1))
        self.wip_hist.append(round(wip, 1))
        stations = {}
        for s in STATIONS:
            lo, hi = self.band[s]
            stations[s] = dict(est=None if self.est[s] is None else round(self.est[s], 1), lo=None if lo is None else round(lo, 1), hi=None if hi is None else round(hi, 1),
                               level=self.hist[s][-1][1], shap=self.shap[s], cycle=self.cycle[s], unit=self.unit[s], truth=self.truth[s], status=self.status[s])
        return dict(type="state", t=self.t, stations=stations, wip=round(wip, 1), queues={s: round(queues[s], 1) for s in STATIONS},
                    events=new_events, recs=recs, autopilot=self.autopilot, totals={k: round(v) for k, v in self.totals.items()})

    def init_msg(self):
        return dict(type="init", t=self.t, stations=STATIONS, theta=THETA, warn=THETA + WARN_MARGIN, cap=RUL_CAP, hist=self.hist, wip=self.wip_hist, queues=self.q_hist,
                    log=self.log, autopilot=self.autopilot, totals={k: round(v) for k, v in self.totals.items()}, cost_m={s: round(v) for s, v in self.cost_m.items()}, cost_f={s: round(v) for s, v in self.cost_f.items()}, params=self.params)


async def main(plant_url, port):
    twin = Twin()
    uis = set()
    plant_ws = {"ws": None}
    last = {"recs": []}

    async def to_plant(obj):
        if plant_ws["ws"] is not None:
            await plant_ws["ws"].send(json.dumps(obj))

    async def ui_handler(ws):
        uis.add(ws)
        try:
            await ws.send(json.dumps(twin.init_msg()))
            async for raw in ws:
                m = json.loads(raw)
                c = m.get("cmd")
                if c == "autopilot":
                    twin.autopilot = bool(m["on"])
                    websockets.broadcast(uis, json.dumps(dict(type="autopilot", on=twin.autopilot)))
                elif c == "order":
                    s = m["station"]
                    twin.sent[s] = True
                    await to_plant(dict(cmd="command", station=s, action="maintain"))
                elif c == "params":
                    twin.set_params(m)
                    await to_plant(dict(cmd="params", down_m=twin.params["down_m"], down_f=twin.params["down_f"]))
                    websockets.broadcast(uis, json.dumps(dict(type="params", params=twin.params, cost_m={s: round(v) for s, v in twin.cost_m.items()}, cost_f={s: round(v) for s, v in twin.cost_f.items()})))
                elif c == "inject_failure":
                    await to_plant(dict(cmd="command", station=m["station"], action="fail"))
                elif c in ("speed", "pause"):
                    await to_plant(m)
                elif c == "reset":
                    twin.reset()
                    await to_plant(dict(cmd="reset", seed=int(m.get("seed", 0))))
        finally:
            uis.discard(ws)

    async def plant_loop():
        async for ws in connect(plant_url, max_size=None):
            try:
                plant_ws["ws"] = ws
                print("[twin] συνδέθηκε στο εργοστάσιο", flush=True)
                async for raw in ws:
                    m = json.loads(raw)
                    if m["type"] == "hello":
                        twin.reset()
                        twin.ingest_history(m["history"])
                        websockets.broadcast(uis, json.dumps(twin.init_msg()))
                    elif m["type"] == "tick":
                        new_events, recs, orders = twin.ingest(m)
                        for s in orders:
                            await to_plant(dict(cmd="command", station=s, action="maintain"))
                        wip, queues = await asyncio.to_thread(twin.line_model)
                        snap = twin.snapshot(wip, queues, new_events, [r for r in recs if r["station"] not in orders])
                        websockets.broadcast(uis, json.dumps(snap))
            except websockets.ConnectionClosed:
                plant_ws["ws"] = None
                print("[twin] χάθηκε η σύνδεση, ξαναπροσπαθώ…", flush=True)

    async with serve(ui_handler, "127.0.0.1", port, max_size=None):
        print(f"[twin] οθόνες στο ws://127.0.0.1:{port}", flush=True)
        await plant_loop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="ws://127.0.0.1:8764")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    asyncio.run(main(a.plant, a.port))
