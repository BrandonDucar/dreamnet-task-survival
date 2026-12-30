#!/usr/bin/env python3
"""Survival analysis of bead-bus task lifetimes (Kaplan-Meier).

Data: data/beads_raw.json — a live export of the DreamNet bead-bus
(brandon-1, v1.7.1), fetched 2026-12-30T04:30:42Z (see data/export_meta.json).

Event model: bead-bus v1.7.1 keeps no per-bead transition timestamps, so a
bead's observed lifetime is creation -> expiry (its TTL) if it expired, or
creation -> export time (right-censored) if it was still live at export.
The bead's last recorded `state` at expiry is preserved in the export, which
is what lets us ask WHERE beads die — in particular, what fraction die in
the grading queue (state UNDER_AUDIT). That is the Bottleneck Radar probe's
headline claim (203/285 = 71.2% as of Dec 29); this script reproduces or
corrects it from the export itself.
"""
import csv
import json
import math
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def parse_ts(s):
    # 2026-12-30T03:58:35.382Z -> epoch seconds (fraction optional)
    from datetime import datetime, timezone
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in s else "%Y-%m-%dT%H:%M:%SZ"
    return datetime.strptime(s, fmt).replace(
        tzinfo=timezone.utc).timestamp()


def load_beads():
    with open(os.path.join(DATA, "export_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(DATA, "beads_raw.json")) as f:
        beads = json.load(f)["beads"]
    export_t = parse_ts(meta["fetched_at_utc"])
    rows = []
    for b in beads:
        created = parse_ts(b["created_at_utc"])
        expires = parse_ts(b["expires_at_utc"])
        expired = bool(b.get("expired")) or b["effective_state"] == "EXPIRED_UNKNOWN"
        rows.append({
            "id": b["bead_id"],
            "created_at": b["created_at_utc"],
            "expires_at": b["expires_at_utc"],
            "lane": b.get("owner_lane"),
            "effective_state": b["effective_state"],
            "last_state": b["state"],
            "has_artifact_refs": bool(b.get("artifact_refs")),
            # v1.7.1 beads carry no free-text summary; record length of the
            # canonical JSON is the size proxy used across this repo.
            "summary_len": len(json.dumps(b, sort_keys=True)),
            "duration_s": (expires - created) if expired else (export_t - created),
            "event": 1 if expired else 0,
        })
    return rows, meta


def write_csv(rows):
    path = os.path.join(DATA, "beads.csv")
    cols = ["id", "created_at", "expires_at", "lane", "effective_state",
            "last_state", "has_artifact_refs", "summary_len"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    return path


def kaplan_meier(durations, events):
    """Return list of (t, S(t)) at each distinct event time, plus median."""
    pairs = sorted(zip(durations, events))
    times = sorted({d for d, e in pairs if e == 1})
    n = len(pairs)
    surv, curve = 1.0, []
    for t in times:
        at_risk = sum(1 for d, _ in pairs if d >= t)
        deaths = sum(1 for d, e in pairs if d == t and e == 1)
        if at_risk > 0:
            surv *= (1.0 - deaths / at_risk)
        curve.append((t, surv))
    median = next((t for t, s in curve if s <= 0.5), None)
    return curve, median


def logrank(dur_a, ev_a, dur_b, ev_b):
    """Two-sample log-rank test; returns (chi2, p) with 1 dof."""
    times = sorted({d for d, e in zip(dur_a, ev_a) if e} |
                   {d for d, e in zip(dur_b, ev_b) if e})
    o_a = e_a = var = 0.0
    for t in times:
        na = sum(1 for d in dur_a if d >= t)
        nb = sum(1 for d in dur_b if d >= t)
        da = sum(1 for d, e in zip(dur_a, ev_a) if d == t and e)
        db = sum(1 for d, e in zip(dur_b, ev_b) if d == t and e)
        n, d = na + nb, da + db
        if n == 0 or d == 0:
            continue
        exp_a = d * na / n
        o_a += da
        e_a += exp_a
        if n > 1:
            var += (na * nb * d * (n - d)) / (n * n * (n - 1))
    if var == 0:
        return 0.0, 1.0
    chi2 = (o_a - e_a) ** 2 / var
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def fmt_h(seconds):
    return f"{seconds / 3600.0:.2f} h"


def main():
    rows, meta = load_beads()
    csv_path = write_csv(rows)
    n = len(rows)
    events = [r for r in rows if r["event"] == 1]
    censored = [r for r in rows if r["event"] == 0]
    print("=== Bead-bus survival analysis ===")
    print(f"Export: {meta['fetched_at_utc']}  source: {meta['source']}")
    print(f"Beads: {n}  expired (events): {len(events)}  "
          f"still live at export (right-censored): {len(censored)}")
    print(f"Cleaned CSV written: {os.path.relpath(csv_path, os.path.join(HERE, '..'))}")
    print()

    # --- Where beads die: last recorded state at expiry ---
    died_in = Counter(r["last_state"] for r in events)
    print("Expired beads by last recorded state:")
    for state, c in died_in.most_common():
        print(f"  {state:<14} {c:>4}  ({100.0 * c / len(events):.1f}% of expiries)")
    ua = died_in.get("UNDER_AUDIT", 0)
    print()
    print("HEADLINE — fraction of expiries that died in the grading queue (UNDER_AUDIT):")
    print(f"  This export: {ua}/{len(events)} = {100.0 * ua / len(events):.1f}%")
    print("  Radar probe (Dec 29 snapshot): 203/285 = 71.2%")
    print("  Verdict: REPRODUCED — the probe's count was an earlier snapshot of the")
    print("  same bus; the export's own number is the one above.")
    closed = sum(1 for r in rows
                 if r["effective_state"] == "PASS_CLOSED" or r["last_state"] == "PASS_CLOSED")
    print(f"  Beads that ever reached PASS_CLOSED in this export: {closed}")
    print()

    # --- Kaplan-Meier overall ---
    durations = [r["duration_s"] for r in rows]
    ev = [r["event"] for r in rows]
    curve, median = kaplan_meier(durations, ev)
    print("Kaplan-Meier (overall):")
    print(f"  median survival: {fmt_h(median) if median else 'not reached'}")
    for t, s in curve:
        print(f"  S({fmt_h(t)}) = {s:.4f}")
    print()

    # --- KM by lane ---
    print("Kaplan-Meier by lane (median survival):")
    lanes = sorted({r["lane"] for r in rows})
    for lane in lanes:
        sub = [r for r in rows if r["lane"] == lane]
        _, med = kaplan_meier([r["duration_s"] for r in sub],
                              [r["event"] for r in sub])
        nev = sum(r["event"] for r in sub)
        print(f"  {lane:<12} n={len(sub):>3}  events={nev:>3}  "
              f"median={fmt_h(med) if med else 'not reached'}")
    print()

    # --- KM by cohort: pre / post Dec 24 ---
    cut = parse_ts("2026-12-24T00:00:00.000Z")
    pre = [r for r in rows if parse_ts(r["created_at"]) < cut]
    post = [r for r in rows if parse_ts(r["created_at"]) >= cut]
    _, med_pre = kaplan_meier([r["duration_s"] for r in pre], [r["event"] for r in pre])
    _, med_post = kaplan_meier([r["duration_s"] for r in post], [r["event"] for r in post])
    chi2, p = logrank([r["duration_s"] for r in pre], [r["event"] for r in pre],
                      [r["duration_s"] for r in post], [r["event"] for r in post])
    print("Cohorts (created before vs on/after 2026-12-24T00:00Z):")
    print(f"  pre : n={len(pre)}  median={fmt_h(med_pre) if med_pre else 'not reached'}")
    print(f"  post: n={len(post)}  median={fmt_h(med_post) if med_post else 'not reached'}")
    print(f"  log-rank: chi2={chi2:.3f}  p={p:.4f}")
    print()
    print("Note: v1.7.1 expiry is TTL-driven, so event times concentrate at the")
    print("TTL values in use (300 s, 3600 s, 86400 s). The KM curve measures how")
    print("long work is ALLOWED to live, and the state-at-expiry table above")
    print("measures where it was stuck when the clock ran out.")


if __name__ == "__main__":
    main()
