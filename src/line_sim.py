"""Προσομοίωση της γραμμής παραγωγής 4 σταθμών (SimPy) με γεγονός διακοπής.

Ίδια λογική με το notebook 03: μετράται ο συνολικός χρόνος παραμονής των προϊόντων στη γραμμή
(προϊόντα-ώρες) με και χωρίς διακοπή του σταθμού συναρμολόγησης, με κοινούς τυχαίους αριθμούς.
"""
import random

import numpy as np
import simpy

STATIONS = ["Κοπή", "Συναρμολόγηση", "Έλεγχος", "Συσκευασία"]
MEAN_TIME = {"Κοπή": 4.0, "Συναρμολόγηση": 6.0, "Έλεγχος": 4.5, "Συσκευασία": 3.0}  # λεπτά


def line_product_hours(downtime_h=0.0, interarrival=7.0, horizon_h=120.0, t0_h=10.0, seed=0, station="Συναρμολόγηση"):
    """Συνολικός χρόνος παραμονής όλων των προϊόντων στη γραμμή (προϊόντα-ώρες).
    Η διακοπή αφορά τον σταθμό `station` (προεπιλογή: συναρμολόγηση, το σημείο συμφόρησης)."""
    rng = random.Random(seed)
    env = simpy.Environment()
    machine = {s: simpy.PriorityResource(env, capacity=1) for s in STATIONS}
    arrivals, finish = [], {}

    def product(env, pid, times):
        for s, t in zip(STATIONS, times):
            with machine[s].request(priority=1) as req:
                yield req
                yield env.timeout(t)
        finish[pid] = env.now

    def source(env):
        while True:
            yield env.timeout(rng.expovariate(1 / interarrival))
            times = [rng.uniform(0.7 * MEAN_TIME[s], 1.3 * MEAN_TIME[s]) for s in STATIONS]
            arrivals.append(env.now)
            env.process(product(env, len(arrivals) - 1, times))

    def breakdown(env):
        yield env.timeout(t0_h * 60)
        with machine[station].request(priority=0) as req:
            yield req
            yield env.timeout(downtime_h * 60)

    env.process(source(env))
    if downtime_h > 0:
        env.process(breakdown(env))
    horizon = horizon_h * 60
    env.run(until=horizon)
    return sum(finish.get(i, horizon) - a for i, a in enumerate(arrivals)) / 60


def extra_product_hours(downtime_h, n=20, station="Συναρμολόγηση"):
    """Μέσες επιπλέον προϊόντα-ώρες λόγω διακοπής διάρκειας downtime_h στον σταθμό `station` (n επαναλήψεις)."""
    diffs = [line_product_hours(downtime_h, seed=s, station=station) - line_product_hours(0.0, seed=s)
             for s in range(n)]
    return float(np.mean(diffs)), float(np.std(diffs))


def extra_all_stations(downtime_h, n=20):
    """Το ίδιο για κάθε σταθμό. Η γραμμή αναφοράς (χωρίς διακοπή) υπολογίζεται μία φορά ανά σπόρο."""
    base = [line_product_hours(0.0, seed=s) for s in range(n)]
    out = {}
    for st in STATIONS:
        diffs = [line_product_hours(downtime_h, seed=s, station=st) - base[s] for s in range(n)]
        out[st] = (float(np.mean(diffs)), float(np.std(diffs)))
    return out


def simulate_line(events, horizon_h, interarrival=7.0, seed=0):
    """Προσομοίωση της γραμμής με λίστα γεγονότων στάσης και δειγματοληψία ανά ώρα.

    events: λίστα (σταθμός, ώρα έναρξης, διάρκεια σε ώρες). Η στάση ξεκινά μόλις ολοκληρωθεί η εργασία που
    εκτελείται εκείνη τη στιγμή και προηγείται των προϊόντων που περιμένουν.
    Επιστρέφει προϊόντα εν εξελίξει (WIP) και μήκη ουρών ανά ώρα, καθώς και χρόνους ολοκλήρωσης και παραμονής.
    """
    rng = random.Random(seed)
    env = simpy.Environment()
    machine = {s: simpy.PriorityResource(env, capacity=1) for s in STATIONS}
    n = int(horizon_h)
    wip = np.zeros(n + 1)
    queues = {s: np.zeros(n + 1) for s in STATIONS}
    arrivals, finish_t, flow = [], [], []

    def product(env, times, t_in):
        for s, t in zip(STATIONS, times):
            with machine[s].request(priority=1) as req:
                yield req
                yield env.timeout(t)
        finish_t.append(env.now / 60)
        flow.append((env.now - t_in) / 60)

    def source(env):
        while True:
            yield env.timeout(rng.expovariate(1 / interarrival))
            times = [rng.uniform(0.7 * MEAN_TIME[s], 1.3 * MEAN_TIME[s]) for s in STATIONS]
            arrivals.append(env.now)
            env.process(product(env, times, env.now))

    def stop(env, station, start_h, duration_h):
        yield env.timeout(start_h * 60)
        with machine[station].request(priority=0) as req:
            yield req
            yield env.timeout(duration_h * 60)

    def monitor(env):
        for h in range(n + 1):
            wip[h] = len(arrivals) - len(finish_t)
            for s in STATIONS:
                queues[s][h] = len(machine[s].queue)
            yield env.timeout(60)

    env.process(source(env))
    env.process(monitor(env))
    for station, start_h, duration_h in events:
        env.process(stop(env, station, start_h, duration_h))
    env.run(until=n * 60 + 1)
    return dict(wip=wip, queues=queues, finish_t=np.array(finish_t), flow=np.array(flow))
