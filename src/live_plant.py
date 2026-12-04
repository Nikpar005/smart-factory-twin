"""Εικονικό εργοστάσιο: η «φυσική οντότητα» του twin.

Τρέχει ως ξεχωριστή διεργασία. Κάθε tick = 1 ώρα λειτουργίας. Για κάθε σταθμό παράγει τα δεδομένα
αισθητήρων ενός κινητήρα (C-MAPSS) που φθείρεται, και δέχεται εντολές από το twin:
  maintain  προγραμματισμένη συντήρηση (στάση 2 ώρες, μετά νέα μηχανή)
  fail      τυχαία βλάβη χωρίς προειδοποίηση (στάση 8 ώρες)
Το εργοστάσιο ΔΕΝ στέλνει την πραγματική RUL για χρήση από το twin (μόνο στο πεδίο `truth`,
για έλεγχο της ακρίβειας). Αν το twin δεν δράσει, η μηχανή χαλάει όταν τελειώσει η ζωή της.

Εκτέλεση:  python src/live_plant.py [--port 8764] [--sec 1.0]
"""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import websockets
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_train, useful_features  # noqa: E402
from line_sim import STATIONS  # noqa: E402

DOWN_M, DOWN_F = 2, 8
START_RUL = {"Κοπή": 85, "Συναρμολόγηση": 38, "Έλεγχος": 120, "Συσκευασία": 150}
HIST = 5


class Plant:
    def __init__(self):
        train = load_train()
        self.feat = useful_features(train)
        self.life = train.groupby("unit")["cycle"].max().to_dict()
        self.rows = {u: g[self.feat].to_numpy(dtype=float) for u, g in train.groupby("unit")}
        self.down_m, self.down_f = DOWN_M, DOWN_F
        self.reset(0)

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.t, self.used, self.st, self.cmd = 0, set(), {}, {}
        for s in STATIONS:
            self._new_engine(s, START_RUL[s])

    def _new_engine(self, s, rul0=None):
        if s in self.st:
            self.used.discard(self.st[s]["unit"])
        need = (rul0 or 0) + (HIST + 2)
        pool = [u for u, L in self.life.items() if L >= need and u not in self.used]
        u = self.rng.choice(pool)
        self.used.add(u)
        L = self.life[u]
        self.st[s] = dict(unit=u, life=L, cycle=(L - rul0) if rul0 else 0, status="running", down_left=0, kind=None)

    def history(self):
        out = {}
        for s in STATIONS:
            e = self.st[s]
            lo = max(1, e["cycle"] - HIST + 1)
            out[s] = [self.rows[e["unit"]][c - 1].tolist() for c in range(lo, e["cycle"] + 1)]
        return out

    def command(self, station, action):
        if station in self.st and action in ("maintain", "fail"):
            self.cmd[station] = action

    def tick(self):
        self.t += 1
        events, readings = [], {}
        for s in STATIONS:
            e = self.st[s]
            action = self.cmd.pop(s, None)
            if e["status"] == "running" and action == "maintain":
                e.update(status="down", kind="maint", down_left=self.down_m)
                events.append(dict(type="maintenance", station=s, t=self.t, true_rul=e["life"] - e["cycle"], unit=e["unit"]))
            elif e["status"] == "running" and action == "fail":
                e.update(status="down", kind="fail", down_left=self.down_f)
                events.append(dict(type="random_failure", station=s, t=self.t, true_rul=e["life"] - e["cycle"], unit=e["unit"]))
            if e["status"] == "down":
                readings[s] = dict(status="down", kind=e["kind"])
                e["down_left"] -= 1
                if e["down_left"] <= 0:
                    self._new_engine(s)
                    events.append(dict(type="restart", station=s, t=self.t))
                continue
            e["cycle"] += 1
            true_rul = e["life"] - e["cycle"]
            readings[s] = dict(status="running", unit=e["unit"], cycle=e["cycle"], sensors=self.rows[e["unit"]][e["cycle"] - 1].tolist(), truth=true_rul)
            if true_rul <= 0:
                e.update(status="down", kind="fail", down_left=self.down_f)
                events.append(dict(type="failure", station=s, t=self.t, true_rul=0, unit=e["unit"]))
        return dict(type="tick", t=self.t, readings=readings, events=events)


async def main(port, sec):
    plant = Plant()
    clients, cfg = set(), dict(sec=sec, run=True)

    async def handler(ws):
        clients.add(ws)
        try:
            await ws.send(json.dumps(dict(type="hello", features=plant.feat, stations=STATIONS, t=plant.t, history=plant.history())))
            async for raw in ws:
                m = json.loads(raw)
                if m.get("cmd") == "command":
                    plant.command(m["station"], m["action"])
                elif m.get("cmd") == "speed":
                    cfg["sec"] = max(0.02, float(m["sec"]))
                elif m.get("cmd") == "params":
                    plant.down_m, plant.down_f = int(m.get("down_m", plant.down_m)), int(m.get("down_f", plant.down_f))
                elif m.get("cmd") == "pause":
                    cfg["run"] = bool(m.get("run", True))
                elif m.get("cmd") == "reset":
                    plant.reset(int(m.get("seed", 0)))
                    msg = json.dumps(dict(type="hello", features=plant.feat, stations=STATIONS, t=plant.t, history=plant.history()))
                    websockets.broadcast(clients, msg)
        finally:
            clients.discard(ws)

    async def clock():
        while True:
            await asyncio.sleep(cfg["sec"])
            if cfg["run"] and clients:
                websockets.broadcast(clients, json.dumps(plant.tick()))

    async with serve(handler, "127.0.0.1", port):
        print(f"[plant] ακούει στο ws://127.0.0.1:{port}  (1 tick = {sec} s = 1 ώρα λειτουργίας)", flush=True)
        await clock()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8764)
    ap.add_argument("--sec", type=float, default=1.0)
    a = ap.parse_args()
    asyncio.run(main(a.port, a.sec))
