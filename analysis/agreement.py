#!/usr/bin/env python3
"""Inter-rater agreement across DreamNet's grading families.

Sources (snapshotted into the record Dec 29-30, 2026):
  - Grading Corps receipts: ~/workspace/dreamnet/grading-corps/receipts/*.json
    Each job was graded by 2+ graders from named model families; a grade's
    verdict is one of PASS / PARTIAL / FAIL / UNKNOWN. UNKNOWN (timeout or
    unparseable rail output) is kept as its own category throughout —
    it is data about the grading lane, not a row to drop.
  - Fish Jury receipts: ~/workspace/dreamnet/fish-jury/jury-receipt-*.json
    Each juror votes flag / no-flag (commit-reveal); abstentions arrive as
    vote entries with status != VOTED and are counted as their own category.

Statistics: Fleiss' kappa in its generalized form (per-subject rater counts
may vary), plus pairwise Cohen's kappa for the Corps' two-grader jobs.
Both estimators are implemented here from the definitions, stdlib only.
"""
import glob
import json
import os
from collections import Counter, defaultdict

CORPS_DIR = os.path.expanduser("~/workspace/dreamnet/grading-corps/receipts")
JURY_GLOB = os.path.expanduser("~/workspace/dreamnet/fish-jury/jury-receipt-*.json")
CORPS_CATEGORIES = ["PASS", "PARTIAL", "FAIL", "UNKNOWN"]


def fleiss_kappa(subjects, categories):
    """subjects: list of dicts {category: count}. Generalized Fleiss' kappa
    allowing a different number of raters per subject. Returns (kappa, Pbar, Pe)."""
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    totals = [0] * k
    p_sum = 0.0
    used = 0
    for s in subjects:
        n = sum(s.values())
        if n < 2:
            continue
        used += 1
        ss = 0
        for c, cnt in s.items():
            totals[idx[c]] += cnt
            ss += cnt * cnt
        p_sum += (ss - n) / (n * (n - 1))
    if used == 0:
        return None, None, None
    p_bar = p_sum / used
    total_ratings = sum(totals)
    pe = sum((t / total_ratings) ** 2 for t in totals)
    if pe == 1.0:
        return 1.0, p_bar, pe
    return (p_bar - pe) / (1.0 - pe), p_bar, pe


def cohens_kappa(pairs, categories):
    """pairs: list of (rating_a, rating_b). Returns (kappa, observed_agreement)."""
    n = len(pairs)
    if n == 0:
        return None, None
    agree = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in categories)
    if pe == 1.0:
        return 1.0, agree
    return (agree - pe) / (1.0 - pe), agree


def main():
    print("=== Inter-rater agreement: Grading Corps ===")
    corps_subjects = []
    pairs = []
    fam_dist = defaultdict(Counter)
    jobs = 0
    unanimous = 0
    unanimous_substantive = 0
    substantive_jobs = 0
    for path in sorted(glob.glob(os.path.join(CORPS_DIR, "*.json"))):
        with open(path) as f:
            receipt = json.load(f)
        grades = receipt.get("grades", [])
        if len(grades) < 2:
            continue
        jobs += 1
        counts = Counter()
        for g in grades:
            v = g.get("verdict") or "UNKNOWN"
            counts[v] += 1
            fam_dist[g.get("family") or "unknown"][v] += 1
        corps_subjects.append(dict(counts))
        if len(counts) == 1:
            unanimous += 1
        sub = {c: n for c, n in counts.items() if c != "UNKNOWN"}
        if sum(sub.values()) >= 2:
            substantive_jobs += 1
            if len(sub) == 1:
                unanimous_substantive += 1
        if len(grades) == 2:
            pairs.append((grades[0].get("verdict") or "UNKNOWN",
                          grades[1].get("verdict") or "UNKNOWN"))
    total_grades = sum(sum(s.values()) for s in corps_subjects)
    unk = sum(s.get("UNKNOWN", 0) for s in corps_subjects)
    print(f"Jobs with >=2 grades: {jobs}   total grades: {total_grades}")
    print(f"UNKNOWN grades (timeout / unparseable — counted, not dropped): "
          f"{unk} ({100.0 * unk / total_grades:.1f}% of all grades)")
    kappa, pbar, pe = fleiss_kappa(corps_subjects, CORPS_CATEGORIES)
    print(f"Fleiss' kappa (all categories incl. UNKNOWN): {kappa:.3f} "
          f"(Pbar={pbar:.3f}, Pe={pe:.3f})")
    sub_subjects = [{c: n for c, n in s.items() if c != "UNKNOWN"}
                    for s in corps_subjects]
    kappa2, pbar2, pe2 = fleiss_kappa(sub_subjects,
                                      [c for c in CORPS_CATEGORIES if c != "UNKNOWN"])
    print(f"Fleiss' kappa (substantive verdicts only, sensitivity): {kappa2:.3f} "
          f"(Pbar={pbar2:.3f}, Pe={pe2:.3f})")
    ck, agree = cohens_kappa(pairs, CORPS_CATEGORIES)
    print(f"Cohen's kappa (two-grader jobs, slot order as recorded, n={len(pairs)}): "
          f"{ck:.3f}  raw agreement {100.0 * agree:.1f}%")
    print(f"Disagreement rate (jobs not unanimous, all grades): "
          f"{jobs - unanimous}/{jobs} = {100.0 * (jobs - unanimous) / jobs:.1f}%")
    print(f"Disagreement rate (jobs with >=2 substantive verdicts): "
          f"{substantive_jobs - unanimous_substantive}/{substantive_jobs} = "
          f"{100.0 * (substantive_jobs - unanimous_substantive) / max(substantive_jobs,1):.1f}%")
    print("Per-family verdict distribution (Corps):")
    for fam in sorted(fam_dist):
        dist = fam_dist[fam]
        tot = sum(dist.values())
        cells = "  ".join(f"{c}={dist.get(c, 0)}" for c in CORPS_CATEGORIES)
        print(f"  {fam:<12} n={tot:>2}  {cells}")
    print()

    print("=== Inter-rater agreement: Fish Jury ===")
    subjects_flag = []
    subjects_with_abstain = []
    fam_dist_j = defaultdict(Counter)
    outcomes = Counter()
    parsed = 0
    unparseable = []
    disagreements = 0
    voted_subjects = 0
    for path in sorted(glob.glob(JURY_GLOB)):
        try:
            with open(path) as f:
                receipt = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            unparseable.append(os.path.basename(path))
            continue
        parsed += 1
        outcomes[receipt.get("outcome")] += 1
        counts_flag = Counter()
        counts_full = Counter()
        for v in receipt.get("votes", []):
            fam = v.get("family") or "unknown"
            if v.get("status") == "VOTED":
                lab = "FLAG" if v.get("verdict", {}).get("flag") else "NO_FLAG"
                counts_flag[lab] += 1
                counts_full[lab] += 1
                fam_dist_j[fam][lab] += 1
            else:
                counts_full["ABSTAIN"] += 1
                fam_dist_j[fam]["ABSTAIN"] += 1
        subjects_flag.append(dict(counts_flag))
        subjects_with_abstain.append(dict(counts_full))
        if sum(counts_flag.values()) >= 2:
            voted_subjects += 1
            if len(counts_flag) > 1:
                disagreements += 1
    print(f"Jury receipts parsed: {parsed}   unparseable files (counted, named): "
          f"{len(unparseable)} {unparseable}")
    print(f"Receipt outcomes: {dict(outcomes)}")
    k1, pb1, pe1 = fleiss_kappa(subjects_flag, ["FLAG", "NO_FLAG"])
    print(f"Fleiss' kappa (VOTED votes only, FLAG vs NO_FLAG): {k1:.3f} "
          f"(Pbar={pb1:.3f}, Pe={pe1:.3f})")
    k2, pb2, pe2 = fleiss_kappa(subjects_with_abstain, ["FLAG", "NO_FLAG", "ABSTAIN"])
    print(f"Fleiss' kappa (ABSTAIN as third category, sensitivity): {k2:.3f} "
          f"(Pbar={pb2:.3f}, Pe={pe2:.3f})")
    print(f"Disagreement rate (receipts with a split VOTED vote): "
          f"{disagreements}/{voted_subjects} = "
          f"{100.0 * disagreements / max(voted_subjects,1):.1f}%")
    print("Per-family vote distribution (Jury):")
    for fam in sorted(fam_dist_j):
        dist = fam_dist_j[fam]
        tot = sum(dist.values())
        cells = "  ".join(f"{c}={dist.get(c, 0)}" for c in ["FLAG", "NO_FLAG", "ABSTAIN"])
        print(f"  {fam:<12} n={tot:>2}  {cells}")
    print()
    print("Reading the numbers: kappa near 0 = agreement no better than the")
    print("base rates predict; negative = systematic disagreement. On the Corps,")
    print("the UNKNOWN share is itself a finding — a large slice of 'grading'")
    print("capacity' is timeouts, concentrated in the local-qwen (Loyal) family.")


if __name__ == "__main__":
    main()
