# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name.
"""Unit tests for strong_regular.py (Amendment 2). Need numpy and the pinned grammars.py and
recursion_test.py next to this file (gate_strong.py fetches them). Run:
python -m unittest -v test_strong_regular"""
import json
import unittest

import numpy as np

import recursion_test as rt
import strong_regular as sr
from grammars import HMM, compress, fit_em, hmm_em_batch, hmm_loglik_batch, hmm_sample


def toy(n=150, seed=1, V=3):
    rng = np.random.default_rng(seed)
    src = HMM(2, V, rng=np.random.default_rng(5), pseudo=0.01)
    return [hmm_sample(src, rng, 6) for _ in range(n)]


def fake_real(d_h, p_h, d_r, p_r, F_r=0.5, best_k="shmm12", best_reg="ng4", tot_s=-100.0,
              tot_n=-99.0, repro=True):
    st = lambda d, p, F: {"F": F, "F_noise": 0.4, "mean_elld": d, "p_t_folds": p, "p_Q": 0.5}  # noqa: E731
    return {"summary": {"best_ngram": "ng4", "best_strong_hmm": best_k, "best_pcfg": "pcfg12_0.01",
                        "best_regular": best_reg, "totals": {best_k: tot_s, "ng4": tot_n},
                        "vs_ngram": st(0.0, 0.5, 0.5), "vs_strong_hmm": st(d_h, p_h, 0.6),
                        "vs_regular": st(d_r, p_r, F_r),
                        "strong_hmm_vs_ngram": st(0.0, 0.5, 0.5)},
            "repro": {"ok": repro}}


def fake_worlds(n_per, d_reg, d_p, F=0.5):
    out = []
    rng = np.random.default_rng(0)
    for f in sr.FAMILIES:
        for w in range(n_per):
            base = d_p if f == "P" else d_reg
            out.append({"family": f, "world": w, "vs_regular_mean_elld": base + 0.001 * rng.standard_normal(),
                        "vs_regular_F": F, "vs_strong_hmm_mean_elld": base})
    return out


class TestStrongFit(unittest.TestCase):
    def test_restart0_seed_is_original_seed(self):
        self.assertEqual(sr.hmm_seed(100, 8, 0), 100 + 101 * 8)
        self.assertNotEqual(sr.hmm_seed(100, 8, 1), sr.hmm_seed(100, 8, 0))

    def test_picks_best_training_restart(self):
        groups = compress(toy())
        h, r, lls = sr.strong_fit(groups, 3, 3, 7, 3, 40)
        self.assertEqual(len(lls), 3)
        self.assertEqual(r, int(np.argmax(lls)))
        self.assertAlmostEqual(sr.train_ll(h, groups), max(lls), places=6)

    def test_restart_zero_equals_single_start(self):
        groups = compress(toy())
        h, r, _ = sr.strong_fit(groups, 3, 3, 7, 1, 40)
        h0 = HMM(3, 3, rng=np.random.default_rng(7 + 303), pseudo=rt.PSEUDO_HMM)
        fit_em(h0, hmm_em_batch, groups, 40, rt.TOL)
        self.assertEqual(r, 0)
        np.testing.assert_allclose(h.T, h0.T)
        np.testing.assert_allclose(h.B, h0.B)

    def test_more_restarts_never_worse_on_training(self):
        groups = compress(toy())
        _, _, l1 = sr.strong_fit(groups, 3, 4, 9, 1, 40)
        _, _, l3 = sr.strong_fit(groups, 3, 4, 9, 3, 40)
        self.assertGreaterEqual(max(l3), max(l1) - 1e-9)


class TestCV(unittest.TestCase):
    def test_reproduces_registered_pipeline(self):
        seqs = toy(120)
        cfg = sr.small_cfg()
        ll, fold, meta = sr.cv_strong(seqs, 3, cfg, 11, repro_ks=(2,))
        ll0, fold0 = rt.cv_all(seqs, 3, cfg["grid"], 11, folds=cfg["folds"],
                               iters=cfg["repro_iters"], orders=cfg["orders"], ks=(2,))
        np.testing.assert_array_equal(fold, fold0)
        for k in ll0:
            np.testing.assert_allclose(ll[k], ll0[k])
        self.assertEqual(len(meta), cfg["folds"])
        for K in cfg["ks"]:
            self.assertIn("shmm%d" % K, ll)
            self.assertTrue(np.isfinite(ll["shmm%d" % K]).all())

    def test_summary_and_reproduction(self):
        seqs = toy(120)
        cfg = sr.small_cfg()
        ll, fold, _ = sr.cv_strong(seqs, 3, cfg, 11, repro_ks=(2,))
        s = sr.summarise_strong(ll, fold, [rt.pcfg_name(N, p) for N, p in cfg["grid"]], cfg["folds"])
        self.assertTrue(s["best_regular"] in (s["best_ngram"], s["best_strong_hmm"]))
        self.assertTrue(s["best_strong_hmm"].startswith("shmm"))
        tot = {k: float(np.sum(v)) for k, v in ll.items()
               if not k.startswith("shmm") and np.isfinite(np.sum(v))}
        self.assertTrue(sr.reproduction(ll, tot)["ok"])
        bad = dict(tot)
        k = sorted(bad)[0]
        bad[k] = bad[k] - 1.0
        self.assertFalse(sr.reproduction(ll, bad)["ok"])
        self.assertFalse(sr.reproduction(ll, {"nothing": 1.0})["ok"])
        json.dumps(s)


class TestGrade(unittest.TestCase):
    def test_r1(self):
        w = fake_worlds(10, 0.0, 0.2)
        self.assertEqual(sr.grade(fake_real(0.03, 0.01, 0.0, 0.5), w, 10)["R1"], "PCFG_STILL_BEYOND_HMM")
        self.assertEqual(sr.grade(fake_real(0.03, 0.20, 0.0, 0.5), w, 10)["R1"], "STRONG_HMM_MATCHES")
        self.assertEqual(sr.grade(fake_real(-0.01, 0.01, 0.0, 0.5), w, 10)["R1"], "STRONG_HMM_MATCHES")

    def test_r2_branches(self):
        w = fake_worlds(10, 0.0, 0.2)
        self.assertEqual(sr.grade(fake_real(0, 1, 0.001, 0.5), w, 10)["R2"], "NO_EDGE_BEYOND_REGULAR")
        self.assertEqual(sr.grade(fake_real(0, 1, 0.05, 0.01), w, 10)["R2"], "EDGE_BEYOND_REGULAR")
        self.assertEqual(sr.grade(fake_real(0, 1, 0.05, 0.20), w, 10)["R2"], "NO_EDGE_BEYOND_REGULAR")
        self.assertEqual(sr.grade(fake_real(0, 1, 0.05, 0.01), fake_worlds(10, 0.0, 0.0), 10)["R2"],
                         "STRONG_PIPELINE_UNDERPOWERED")
        g = sr.grade(fake_real(0, 1, 0.05, 0.01), fake_worlds(3, 0.0, 0.2), 10)
        self.assertEqual(g["R2"], "INSUFFICIENT_WORLDS")
        self.assertIsNone([r for r in g["forecasts"] if r["id"] == "S5"][0]["outcome"])

    def test_forecasts(self):
        g = sr.grade(fake_real(0, 1, 0.001, 0.5, F_r=0.5, best_k="shmm12", best_reg="ng4",
                               tot_s=-100.0, tot_n=-99.0), fake_worlds(10, 0.0, 0.2), 10)
        o = {r["id"]: r["outcome"] for r in g["forecasts"]}
        self.assertEqual(o, {"S1": True, "S2": True, "S3": False, "S4": True, "S5": True,
                             "S6": True, "S7": True, "S8": True})
        self.assertEqual(g["n_graded"], 8)
        self.assertEqual(g["grade_status"], "REGISTERED")
        g2 = sr.grade(fake_real(0, 1, 0.001, 0.5, best_k="shmm8", repro=False),
                      fake_worlds(10, 0.0, 0.2), 10)
        o2 = {r["id"]: r["outcome"] for r in g2["forecasts"]}
        self.assertFalse(o2["S1"])
        self.assertFalse(o2["S7"])
        self.assertTrue(g2["grade_status"].startswith("DESCRIPTIVE"))
        json.dumps(g)
        self.assertIn("R2", sr.grade_md(g))

    def test_nonfinite_world_values_skipped(self):
        w = fake_worlds(10, 0.0, 0.2)
        w.append({"family": "H2", "world": 99, "vs_regular_mean_elld": None, "vs_regular_F": None,
                  "vs_strong_hmm_mean_elld": None})
        g = sr.grade(fake_real(0, 1, 0.001, 0.5), w, 10)
        self.assertEqual(g["families"]["H2"]["n"], 10)


if __name__ == "__main__":
    unittest.main()
