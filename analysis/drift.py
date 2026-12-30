#!/usr/bin/env python3
"""Distribution drift between time cohorts of the bead record.

Same two instruments the DreamNet MLOps flagship uses on model data —
Population Stability Index (PSI) and the two-sample Kolmogorov-Smirnov
test — applied here to the mesh's own task stream: first half vs second
half of the bead record, ordered by creation time.

Variables: observed lifetime (hours) and record length (summary_len in
data/beads.csv — the character length of each bead's canonical JSON record;
bead-bus v1.7.1 carries no free-text summary, so record length is the size
proxy, stated as such). PSI bins are deciles of the first cohort; PSI uses
the standard bands: <0.10 stable, 0.10-0.25 moderate shift, >0.25
significant shift. KS via scipy when importable, else a stdlib fallback
implementing the same statistic and asymptotic p-value.
"""
import csv
import json
import math
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load_rows():
    with open(os.path.join(DATA, "export_meta.json")) as f:
        meta = json.load(f)
    from datetime import datetime, timezone

    def _parse(s):
        fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in s else "%Y-%m-%dT%H:%M:%SZ"
        return datetime.strptime(s, fmt).replace(
            tzinfo=timezone.utc).timestamp()

    export_t = _parse(meta["fetched_at_utc"])
    ts = _parse

    rows = []
    with open(os.path.join(DATA, "beads.csv")) as f:
        for r in csv.DictReader(f):
            created, expires = ts(r["created_at"]), ts(r["expires_at"])
            expired = r["effective_state"] == "EXPIRED_UNKNOWN"
            lifetime_h = ((expires - created) if expired
                          else (export_t - created)) / 3600.0
            rows.append({
                "created": created,
                "lifetime_h": lifetime_h,
                "summary_len": int(r["summary_len"]),
                "last_state": r["last_state"],
                "event": 1 if expired else 0,
            })
    rows.sort(key=lambda r: r["created"])
    return rows


def psi(expected, actual, bins=10):
    """PSI of `actual` against `expected`, binned on expected's quantiles."""
    xs = sorted(expected)
    n = len(xs)
    edges = []
    for i in range(1, bins):
        edges.append(xs[min(n - 1, int(i * n / bins))])
    edges = sorted(set(edges))

    def proportions(vals):
        counts = [0] * (len(edges) + 1)
        for v in vals:
            j = 0
            while j < len(edges) and v > edges[j]:
                j += 1
            counts[j] += 1
        return [max(c / len(vals), 0.0001) for c in counts]

    pe, pa = proportions(expected), proportions(actual)
    return sum((a - e) * math.log(a / e) for a, e in zip(pa, pe))


def ks_2samp(a, b):
    try:
        from scipy.stats import ks_2samp as scipy_ks
        r = scipy_ks(a, b)
        return r.statistic, r.pvalue, "scipy"
    except ImportError:
        sa, sb = sorted(a), sorted(b)
        vals = sorted(set(sa) | set(sb))
        import bisect
        d = 0.0
        for v in vals:
            fa = bisect.bisect_right(sa, v) / len(sa)
            fb = bisect.bisect_right(sb, v) / len(sb)
            d = max(d, abs(fa - fb))
        na, nb = len(a), len(b)
        ne = na * nb / (na + nb)
        lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
        p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam)
                    for j in range(1, 101))
        return d, max(0.0, min(1.0, p)), "stdlib fallback"


def band(p):
    return "stable" if p < 0.10 else ("moderate shift" if p <= 0.25
                                      else "SIGNIFICANT shift")


def main():
    rows = load_rows()
    half = len(rows) // 2
    a, b = rows[:half], rows[half:]
    from datetime import datetime, timezone
    cut = datetime.fromtimestamp(b[0]["created"], tz=timezone.utc)
    print("=== Cohort drift: first half vs second half of the bead record ===")
    print(f"Cohort A (earlier): n={len(a)}   Cohort B (later): n={len(b)}")
    print(f"Split at creation time {cut.strftime('%Y-%m-%dT%H:%M:%SZ')} "
          f"(median of the record)")
    print()
    for var, label in [("lifetime_h", "observed lifetime (hours)"),
                       ("summary_len", "record length (chars, size proxy)")]:
        va = [r[var] for r in a]
        vb = [r[var] for r in b]
        p_psi = psi(va, vb)
        d, p, impl = ks_2samp(va, vb)
        print(f"{label}:")
        print(f"  PSI = {p_psi:.4f}  -> {band(p_psi)}")
        print(f"  KS  D = {d:.4f}  p = {p:.4g}  ({impl})")
        print(f"  mean A = {sum(va)/len(va):.2f}   mean B = {sum(vb)/len(vb):.2f}")
    print()
    for name, cohort in [("A", a), ("B", b)]:
        ev = [r for r in cohort if r["event"] == 1]
        ua = sum(1 for r in ev if r["last_state"] == "UNDER_AUDIT")
        share = 100.0 * ua / len(ev) if ev else 0.0
        print(f"Cohort {name}: expiries={len(ev)}  died in UNDER_AUDIT: "
              f"{ua} ({share:.1f}%)  state mix at expiry: "
              f"{dict(Counter(r['last_state'] for r in ev))}")
    print()
    print("Note: lifetime is TTL-censored by design (see survival.py); drift in")
    print("lifetime mostly tracks the TTL mix (300 s / 3600 s / 86400 s) the")
    print("lanes chose, while drift in record length tracks how much evidence")
    print("beads carried. The state-mix line is the operational drift: whether")
    print("the grading-queue share of deaths is growing or shrinking.")


if __name__ == "__main__":
    main()
