# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""Amendment 2 of primate-recursion-calibration (AMENDMENT-2-STRONG-REGULAR.md): does the PCFG's
edge over our hidden Markov models on the public marmoset calls survive a STRONG regular
baseline (more states, several EM restarts chosen by training likelihood), and does the PCFG's
edge over the best regular model of any kind exceed what regular sources produce?

Imports the pinned pipeline (grammars.py, recursion_test.py from commit 4cc00a5, fetched by
gate_strong.py) unchanged, so the n-gram and PCFG numbers reproduce the registered real run.

  python strong_regular.py real   --data-dir D --out-dir O [--workers 2] [--orig orig_real_results.json]
  python strong_regular.py worlds --data-dir D --out-dir O [--workers 2] [--budget-minutes 540]
  python strong_regular.py grade  --out-dir O
  python strong_regular.py selftest
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import recursion_test as rt  # noqa: E402
from grammars import (HMM, PCFG, batch_ll, compress, fit_em, hmm_em_batch,  # noqa: E402
                      hmm_loglik_batch, hmm_sample, n_params_hmm, pcfg_em_batch)

SEED = rt.SEED
WORLD_SEED_OFFSET = 300000          # new worlds; the registered jobs used offsets 0 and 100000
GEN_SEED_OFFSET = 500000
FAMILIES = ("H2", "B", "P")
REPRO_RTOL = 1e-6

CFG = {
    "folds": rt.FOLDS,               # 20, same fold split as the registered run
    "orders": rt.NGRAM_ORDERS,       # 1..6
    "grid": rt.PCFG_GRID,            # primary grid (6, 0.01), (12, 0.01)
    "repro_iters": rt.EM_ITERS,      # 300, as registered
    "ks": (8, 12, 16),               # strong HMM state counts
    "restarts": 4,                   # random EM starts per K, best by TRAINING log-lik
    "iters": 400,                    # EM steps cap for strong HMMs
    "gen_ks": (4, 6, 8, 10, 12, 16), # H2 generator: BIC over strong fits on all real data
    "min_worlds": 10,
}


def small_cfg():
    """Tiny settings for unit tests and the self-test."""
    return {"folds": 4, "orders": (1, 2), "grid": ((3, 0.01),), "repro_iters": 25,
            "ks": (2, 3), "restarts": 2, "iters": 30, "gen_ks": (2, 3), "min_worlds": 2}


# ----------------------------------------------------------------------------- strong HMM

def hmm_seed(base, K, r):
    """Restart r = 0 uses recursion_test's single-start seed (base + 101 K)."""
    return base + 101 * K + 7919 * r


def train_ll(h, groups):
    return float(sum(w @ hmm_loglik_batch(h, S) for S, w in groups))


def strong_fit(groups, V, K, base_seed, restarts, iters):
    """Fit `restarts` HMMs from different random starts; keep the one with the highest
    training log-likelihood (ties: lowest restart index). Returns (hmm, restart, lls)."""
    best = None
    lls = []
    for r in range(restarts):
        h = HMM(K, V, rng=np.random.default_rng(hmm_seed(base_seed, K, r)), pseudo=rt.PSEUDO_HMM)
        fit_em(h, hmm_em_batch, groups, iters, rt.TOL)
        ll = train_ll(h, groups)
        lls.append(ll)
        if best is None or ll > best[0]:
            best = (ll, r, h)
    return best[2], best[1], lls


# ----------------------------------------------------------------------------- CV

def strong_fold(task):
    seqs, V, train_idx, test_idx, cfg, seed, repro_ks = task
    _, res = rt.fold_logliks((seqs, V, train_idx, test_idx, cfg["grid"], seed,
                              cfg["repro_iters"], cfg["orders"], repro_ks))
    train = [seqs[i] for i in train_idx]
    test = [seqs[i] for i in test_idx]
    groups = compress(train)
    meta = {}
    for K in cfg["ks"]:
        h, r, lls = strong_fit(groups, V, K, seed, cfg["restarts"], cfg["iters"])
        res["shmm%d" % K] = batch_ll(hmm_loglik_batch, h, test)
        meta["shmm%d" % K] = {"restart": int(r), "train_ll": [round(float(x), 6) for x in lls]}
    return test_idx, res, meta


def cv_strong(seqs, V, cfg, seed, repro_ks=(), pool=None):
    """Same fold split and per-fold seeds as recursion_test.cv_all, plus strong HMMs."""
    folds = cfg["folds"]
    fold = rt.fold_ids(len(seqs), folds, seed)
    tasks = [(seqs, V, np.flatnonzero(fold != f), np.flatnonzero(fold == f), cfg,
              seed + 31 * f, tuple(repro_ks)) for f in range(folds)]
    results = pool.map(strong_fold, tasks) if pool is not None else [strong_fold(t) for t in tasks]
    n = len(seqs)
    ll = {}
    meta = []
    for test_idx, res, m in results:
        for k, v in res.items():
            ll.setdefault(k, np.full(n, np.nan))[test_idx] = v
        meta.append(m)
    return ll, fold, meta


def summarise_strong(ll, fold, pcfg_names, folds):
    ng = sorted(k for k in ll if k.startswith("ng"))
    sh = sorted(k for k in ll if k.startswith("shmm"))
    kn, tn = rt.pick(ll, ng)
    ks, ts = rt.pick(ll, sh)
    kp, tp = rt.pick(ll, pcfg_names)
    kr, _ = rt.pick(ll, ng + sh)
    return {"best_ngram": kn, "best_strong_hmm": ks, "best_pcfg": kp, "best_regular": kr,
            "totals": {**tn, **ts, **tp},
            "vs_ngram": rt.fold_stats(ll[kp] - ll[kn], fold, folds),
            "vs_strong_hmm": rt.fold_stats(ll[kp] - ll[ks], fold, folds),
            "vs_regular": rt.fold_stats(ll[kp] - ll[kr], fold, folds),
            "strong_hmm_vs_ngram": rt.fold_stats(ll[ks] - ll[kn], fold, folds)}


def reproduction(ll, orig_totals, rtol=REPRO_RTOL):
    """Compare recomputed totals with the registered run's (keys present in both)."""
    rows = {}
    ok = True
    for k in sorted(orig_totals):
        if k not in ll:
            continue
        a = float(np.sum(ll[k]))
        b = float(orig_totals[k])
        rel = abs(a - b) / max(1.0, abs(b))
        rows[k] = {"recomputed": a, "registered": b, "rel_diff": rel}
        ok = ok and rel <= rtol
    return {"ok": bool(ok and len(rows) > 0), "n_compared": len(rows), "rows": rows}


# ----------------------------------------------------------------------------- real

def cmd_real(args, cfg=CFG):
    t0 = time.time()
    units, seqs, info = rt.read_real(args.data_dir)
    V = len(units)
    print("T0:", json.dumps({k: info[k] for k in ("n_sequences", "c_types", "n_calls")}), flush=True)
    with mp.Pool(args.workers) as pool:
        ll, fold, meta = cv_strong(seqs, V, cfg, SEED, repro_ks=(8,), pool=pool)
    names = [rt.pcfg_name(N, p) for N, p in cfg["grid"]]
    summ = summarise_strong(ll, fold, names, cfg["folds"])
    with open(args.orig, encoding="utf-8") as fh:
        orig = json.load(fh)["primary"]["totals"]
    repro = reproduction(ll, orig)
    res = {"T0": {k: info[k] for k in ("n_sequences", "c_types", "n_calls", "n_distinct",
                                       "length_counts", "units")},
           "cfg": cfg, "summary": summ, "repro": repro, "restart_meta": meta,
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "real_strong.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("repro ok:", repro["ok"], "compared", repro["n_compared"], flush=True)
    for lab in ("vs_ngram", "vs_strong_hmm", "vs_regular", "strong_hmm_vs_ngram"):
        s = summ[lab]
        print(lab, "F %.2f mean %.4f p %s" % (s["F"], s["mean_elld"], s.get("p_t_folds")),
              flush=True)
    print("best:", summ["best_ngram"], summ["best_strong_hmm"], summ["best_pcfg"],
          "regular", summ["best_regular"], flush=True)
    print("real done in %.0f s" % (time.time() - t0), flush=True)
    return 0


# ----------------------------------------------------------------------------- worlds

def fit_generators_strong(seqs, V, cfg, seed=SEED):
    groups = compress(seqs)
    n_seq = len(seqs)
    bic = {}
    best = None
    for K in cfg["gen_ks"]:
        h, r, _ = strong_fit(groups, V, K, seed + GEN_SEED_OFFSET, cfg["restarts"], cfg["iters"])
        b = -2.0 * train_ll(h, groups) + n_params_hmm(K, V) * math.log(n_seq)
        bic[str(K)] = b
        if best is None or b < best[0]:
            best = (b, K, h)
    N, p = rt.GEN_PCFG
    g = PCFG(N, V, rng=np.random.default_rng(seed + 13), pseudo=p)
    fit_em(g, pcfg_em_batch, groups, cfg["repro_iters"], rt.TOL)
    return {"H": best[2], "P": g}, {"h2_bic": bic, "h2_K": best[1], "pcfg": list(rt.GEN_PCFG)}


def make_world(family, gens, real, n, rng, max_len=rt.MAX_LEN):
    if family == "H2":
        return [hmm_sample(gens["H"], rng, max_len) for _ in range(n)]
    return rt.make_world(family, gens, real, n, rng)


LABS = ("vs_ngram", "vs_strong_hmm", "vs_regular", "strong_hmm_vs_ngram")
KEEP = ("F", "F_noise", "mean_elld", "p_t_folds", "p_Q")


def run_world(task):
    family, w, gens, real, V, n, seed, cfg = task
    t0 = time.time()
    rng = np.random.default_rng(seed)
    seqs = make_world(family, gens, real, n, rng)
    ll, fold, _ = cv_strong(seqs, V, cfg, seed)
    s = summarise_strong(ll, fold, [rt.pcfg_name(N, p) for N, p in cfg["grid"]], cfg["folds"])
    lens = np.asarray([len(x) for x in seqs])
    return {"family": family, "world": w, "seed": seed, "seconds": round(time.time() - t0, 1),
            "n_distinct": len(set(seqs)), "max_len": int(lens.max()),
            "share_len1": float(np.mean(lens == 1)),
            "best_ngram": s["best_ngram"], "best_strong_hmm": s["best_strong_hmm"],
            "best_pcfg": s["best_pcfg"], "best_regular": s["best_regular"],
            **{"%s_%s" % (lab, k): s[lab].get(k) for lab in LABS for k in KEEP}}


def world_tasks(gens, real, V, n_worlds, cfg, n=None):
    off = {f: 1000 * i for i, f in enumerate(FAMILIES)}
    n = len(real) if n is None else n
    return [(f, w, gens, real, V, n, SEED + WORLD_SEED_OFFSET + off[f] + w, cfg)
            for w in range(n_worlds) for f in FAMILIES]


def write_worlds(out_dir, ginfo, worlds, stopped, cfg):
    res = {"generators": ginfo, "cfg": cfg, "stopped": stopped, "n_worlds": len(worlds),
           "worlds": sorted(worlds, key=lambda r: (r["family"], r["world"]))}
    tmp = os.path.join(out_dir, "worlds_strong.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    os.replace(tmp, os.path.join(out_dir, "worlds_strong.json"))


def cmd_worlds(args, cfg=CFG):
    t0 = time.time()
    units, real, _ = rt.read_real(args.data_dir)
    V = len(units)
    gens, ginfo = fit_generators_strong(real, V, cfg)
    print("generators:", json.dumps(ginfo), flush=True)
    tasks = world_tasks(gens, real, V, args.worlds, cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    worlds = []
    budget = args.budget_minutes * 60.0
    stopped = "all tasks done"
    pool = mp.Pool(args.workers)
    try:
        it = pool.imap_unordered(run_world, tasks)
        while True:
            remaining = budget - (time.time() - t0)
            if remaining <= 0:
                stopped = "time budget"
                break
            try:
                r = it.next(timeout=remaining)
            except StopIteration:
                break
            except mp.TimeoutError:
                stopped = "time budget"
                break
            worlds.append(r)
            print("%s world %d: D_reg %.4f F_reg %.2f D_shmm %.4f (%.0f s; %d done, %.0f min)" % (
                r["family"], r["world"], r["vs_regular_mean_elld"], r["vs_regular_F"],
                r["vs_strong_hmm_mean_elld"], r["seconds"], len(worlds),
                (time.time() - t0) / 60), flush=True)
            write_worlds(args.out_dir, ginfo, worlds, stopped, cfg)
    finally:
        pool.terminate()
    write_worlds(args.out_dir, ginfo, worlds, stopped, cfg)
    print("stopped:", stopped, "worlds:", len(worlds), flush=True)
    return 0


# ----------------------------------------------------------------------------- grade

FORECASTS = [
    ("S1", "best strong HMM has more than 8 states", 0.80),
    ("S2", "R1 = STRONG_HMM_MATCHES", 0.65),
    ("S3", "best strong HMM total held-out log-lik >= best n-gram's", 0.45),
    ("S4", "best regular model is an n-gram", 0.55),
    ("S5", "R2 = NO_EDGE_BEYOND_REGULAR", 0.80),
    ("S6", "power check passes (median D in P worlds > both regular q95)", 0.70),
    ("S7", "reproduction gate passes", 0.85),
    ("S8", "real F vs best regular <= 0.55", 0.75),
]


def _vals(worlds, family, key):
    out = []
    for r in worlds:
        if r.get("family") != family:
            continue
        v = r.get(key)
        if v is not None and isinstance(v, (int, float)) and math.isfinite(v):
            out.append(float(v))
    return out


def grade(real, worlds, min_worlds):
    s = real["summary"]
    vh, vr = s["vs_strong_hmm"], s["vs_regular"]
    beyond = vh["mean_elld"] > 0 and vh.get("p_t_folds", 1.0) < 0.05
    r1 = "PCFG_STILL_BEYOND_HMM" if beyond else "STRONG_HMM_MATCHES"
    D = {f: _vals(worlds, f, "vs_regular_mean_elld") for f in FAMILIES}
    Fr = {f: _vals(worlds, f, "vs_regular_F") for f in FAMILIES}
    Dh = {f: _vals(worlds, f, "vs_strong_hmm_mean_elld") for f in FAMILIES}
    fam = {}
    for f in FAMILIES:
        if D[f]:
            fam[f] = {"n": len(D[f]), "D_median": float(np.median(D[f])),
                      "D_q95": float(np.quantile(D[f], 0.95)),
                      "share_D_ge_real": float(np.mean(np.asarray(D[f]) >= vr["mean_elld"])),
                      "F_median": float(np.median(Fr[f])),
                      "share_F_ge_real": float(np.mean(np.asarray(Fr[f]) >= vr["F"])),
                      "D_strong_hmm_median": float(np.median(Dh[f])) if Dh[f] else None}
        else:
            fam[f] = {"n": 0}
    power = None
    if any(fam[f]["n"] < min_worlds for f in FAMILIES):
        r2 = "INSUFFICIENT_WORLDS"
    else:
        reg_q95 = max(fam["H2"]["D_q95"], fam["B"]["D_q95"])
        power = fam["P"]["D_median"] > reg_q95
        if not power:
            r2 = "STRONG_PIPELINE_UNDERPOWERED"
        elif (vr["mean_elld"] > fam["H2"]["D_q95"] and vr["mean_elld"] > fam["B"]["D_q95"]
              and vr.get("p_t_folds", 1.0) < 0.05):
            r2 = "EDGE_BEYOND_REGULAR"
        else:
            r2 = "NO_EDGE_BEYOND_REGULAR"
    repro_ok = bool(real.get("repro", {}).get("ok"))
    tot = s["totals"]
    k_best = int(s["best_strong_hmm"][4:])
    outcomes = {
        "S1": k_best > 8,
        "S2": r1 == "STRONG_HMM_MATCHES",
        "S3": tot[s["best_strong_hmm"]] >= tot[s["best_ngram"]],
        "S4": s["best_regular"].startswith("ng"),
        "S5": None if r2 == "INSUFFICIENT_WORLDS" else r2 == "NO_EDGE_BEYOND_REGULAR",
        "S6": power,
        "S7": repro_ok,
        "S8": vr["F"] <= 0.55,
    }
    rows = []
    briers = []
    for fid, text, prior in FORECASTS:
        o = outcomes[fid]
        b = None if o is None else (prior - (1.0 if o else 0.0)) ** 2
        if b is not None:
            briers.append(b)
        rows.append({"id": fid, "forecast": text, "prior": prior, "outcome": o, "brier": b})
    return {"R1": r1, "R2": r2, "repro_ok": repro_ok,
            "grade_status": "REGISTERED" if repro_ok else "DESCRIPTIVE (reproduction failed)",
            "real": {"best_ngram": s["best_ngram"], "best_strong_hmm": s["best_strong_hmm"],
                     "best_pcfg": s["best_pcfg"], "best_regular": s["best_regular"],
                     "vs_strong_hmm": {k: vh.get(k) for k in KEEP},
                     "vs_regular": {k: vr.get(k) for k in KEEP},
                     "vs_ngram": {k: s["vs_ngram"].get(k) for k in KEEP},
                     "strong_hmm_vs_ngram": {k: s["strong_hmm_vs_ngram"].get(k) for k in KEEP}},
            "families": fam, "power": power, "forecasts": rows,
            "mean_brier": float(np.mean(briers)) if briers else None, "n_graded": len(briers)}


def grade_md(g):
    L = ["# Amendment 2 grade: strong regular baseline (job output)", "",
         "Made with AI agents working in MV2's name (MV2, Munim, Inc.); no human expert has "
         "checked this output.", "",
         "| item | value |", "|---|---|",
         "| R1 (PCFG vs strong HMM) | %s |" % g["R1"],
         "| R2 (PCFG vs best regular, calibrated) | %s |" % g["R2"],
         "| reproduction gate | %s |" % g["repro_ok"],
         "| grade status | %s |" % g["grade_status"]]
    for k in ("best_ngram", "best_strong_hmm", "best_pcfg", "best_regular"):
        L.append("| %s | %s |" % (k, g["real"][k]))
    for lab in ("vs_ngram", "vs_strong_hmm", "vs_regular", "strong_hmm_vs_ngram"):
        v = g["real"][lab]
        L.append("| real %s: F; mean ELLD; p | %s; %s; %s |" % (lab, v.get("F"), v.get("mean_elld"),
                                                              v.get("p_t_folds")))
    L += ["", "| family | worlds | median D | q95 D | share D >= real | median F | share F >= real |"
          " median D vs strong HMM |", "|---|---|---|---|---|---|---|---|"]
    for f in FAMILIES:
        r = g["families"][f]
        if not r.get("n"):
            L.append("| %s | 0 | - | - | - | - | - | - |" % f)
            continue
        L.append("| %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %s |" % (
            f, r["n"], r["D_median"], r["D_q95"], r["share_D_ge_real"], r["F_median"],
            r["share_F_ge_real"], r["D_strong_hmm_median"]))
    L += ["", "| id | forecast | prior | outcome | Brier |", "|---|---|---|---|---|"]
    for r in g["forecasts"]:
        L.append("| %s | %s | %.2f | %s | %s |" % (r["id"], r["forecast"], r["prior"], r["outcome"],
                                                  "-" if r["brier"] is None else "%.4f" % r["brier"]))
    L.append("")
    L.append("Mean Brier: %s over %d graded." % (g["mean_brier"], g["n_graded"]))
    return "\n".join(L) + "\n"


def cmd_grade(args, cfg=CFG):
    with open(os.path.join(args.out_dir, "real_strong.json"), encoding="utf-8") as fh:
        real = json.load(fh)
    with open(os.path.join(args.out_dir, "worlds_strong.json"), encoding="utf-8") as fh:
        worlds = json.load(fh)["worlds"]
    g = grade(real, worlds, cfg["min_worlds"])
    with open(os.path.join(args.out_dir, "grade_strong.json"), "w", encoding="utf-8") as fh:
        json.dump(g, fh, indent=1)
    with open(os.path.join(args.out_dir, "GRADE-STRONG.md"), "w", encoding="utf-8") as fh:
        fh.write(grade_md(g))
    print("R1", g["R1"], "R2", g["R2"], "repro", g["repro_ok"], "Brier", g["mean_brier"], flush=True)
    return 0


# ----------------------------------------------------------------------------- self-test

def selftest():
    """Whole pipeline on tiny synthetic data (small config): CV, summary, worlds, grade."""
    cfg = small_cfg()
    rng = np.random.default_rng(7)
    src = HMM(2, 3, rng=np.random.default_rng(3), pseudo=0.01)
    real = [hmm_sample(src, rng, 6) for _ in range(150)]
    ll, fold, meta = cv_strong(real, 3, cfg, 11, repro_ks=(2,))
    summ = summarise_strong(ll, fold, [rt.pcfg_name(N, p) for N, p in cfg["grid"]], cfg["folds"])
    repro = reproduction(ll, {k: float(np.sum(v)) for k, v in ll.items()
                              if not k.startswith("shmm") and np.isfinite(np.sum(v))})
    assert repro["ok"], repro
    gens, ginfo = fit_generators_strong(real, 3, cfg)
    worlds = [run_world(t) for t in world_tasks(gens, real, 3, 2, cfg, n=120)]
    assert len(worlds) == 6 and {w["family"] for w in worlds} == set(FAMILIES)
    g = grade({"summary": summ, "repro": repro}, worlds, cfg["min_worlds"])
    assert g["R2"] in ("NO_EDGE_BEYOND_REGULAR", "EDGE_BEYOND_REGULAR",
                       "STRONG_PIPELINE_UNDERPOWERED"), g["R2"]
    json.dumps(g)
    grade_md(g)
    print("SELFTEST_OK R1 %s R2 %s generator K %s" % (g["R1"], g["R2"], ginfo["h2_K"]), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("real", "worlds", "grade", "selftest"))
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--budget-minutes", type=float, default=600.0)
    ap.add_argument("--orig", default="orig_real_results.json")
    args = ap.parse_args(argv)
    if args.mode == "selftest":
        try:
            return selftest()
        except Exception as exc:  # noqa: BLE001
            print("SELFTEST_FAILED:", repr(exc), flush=True)
            raise
    if args.mode == "grade":
        return cmd_grade(args)
    return cmd_real(args) if args.mode == "real" else cmd_worlds(args)


if __name__ == "__main__":
    sys.exit(main())
