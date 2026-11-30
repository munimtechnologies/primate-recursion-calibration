# Copyright 2026 MV2, Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working in MV2's name. MV2, Munim, Inc., mv2@munimtech.com
"""Checks that READING-STRONG.md matches the raw amendment-2 outputs in results/strong/
(real_strong.json, worlds_strong.json, grade_strong.json) and the registered rules of
AMENDMENT-2-STRONG-REGULAR.md (stdlib only).

Run: python -m unittest -v test_reading_strong
"""
import json
import math
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "strong")
FORECASTS = (("S1", 0.80), ("S2", 0.65), ("S3", 0.45), ("S4", 0.55), ("S5", 0.80),
             ("S6", 0.70), ("S7", 0.85), ("S8", 0.75))
FAMILY_LABEL = {
    "H2": "H2 (strong HMM, K by BIC)",
    "B": "B (bootstrap of real sequences)",
    "P": "P (PCFG, 6 non-terminals)",
}


def _load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _q95(xs):
    # linear interpolation between order statistics (numpy's default percentile)
    s = sorted(xs)
    h = 0.95 * (len(s) - 1)
    lo = int(math.floor(h))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


class TestReadingStrong(unittest.TestCase):
    def setUp(self):
        self.real = _load("real_strong.json")
        self.worlds = _load("worlds_strong.json")
        self.g = _load("grade_strong.json")
        with open(os.path.join(HERE, "READING-STRONG.md"), encoding="utf-8") as f:
            self.text = f.read()
        self.s = self.real["summary"]

    def test_r1(self):
        c = self.s["vs_strong_hmm"]
        self.assertFalse(c["mean_elld"] > 0 and c["p_t_folds"] < 0.05)
        self.assertEqual(self.g["R1"], "STRONG_HMM_MATCHES")
        self.assertIn("## Headline: R1 = STRONG_HMM_MATCHES; R2 = INSUFFICIENT_WORLDS", self.text)
        self.assertIn("**%.4f**" % c["mean_elld"], self.text)
        self.assertIn("p **%.2f**" % c["p_t_folds"], self.text)
        folds = c["fold_elld"]
        self.assertEqual(len(folds), 20)
        wins = sum(1 for x in folds if x > 0)
        self.assertEqual(wins, 12)
        self.assertAlmostEqual(wins / 20.0, c["F"], places=12)
        # mean_elld is pooled over sequences: (total PCFG - total strong HMM) / n_sequences.
        # The unweighted mean of the 20 fold means differs from it only because folds
        # differ slightly in size (checked 2026-11-30: -0.0029659 vs -0.0029680).
        t = self.s["totals"]
        n = self.real["T0"]["n_sequences"]
        pooled = (t["pcfg12_0.01"] - t["shmm16"]) / float(n)
        self.assertAlmostEqual(pooled, c["mean_elld"], places=7)
        self.assertAlmostEqual(sum(folds) / 20.0, c["mean_elld"], places=4)
        worst = sorted(folds)[:2]
        self.assertIn("%.4f and %.4f" % (worst[0], worst[1]), self.text)
        self.assertIn("wins 12 of the 20", self.text)

    def test_best_models_and_totals(self):
        self.assertEqual(self.s["best_ngram"], "ng4")
        self.assertEqual(self.s["best_strong_hmm"], "shmm16")
        self.assertEqual(self.s["best_pcfg"], "pcfg12_0.01")
        self.assertEqual(self.s["best_regular"], "shmm16")
        t = self.s["totals"]
        reg = {k: v for k, v in t.items() if not k.startswith("pcfg")}
        self.assertEqual(max(reg, key=reg.get), "shmm16")
        old = self.real["repro"]["rows"]["hmm8"]["registered"]
        for v in (old, t["ng4"], t["shmm16"], t["pcfg12_0.01"]):
            self.assertIn("| %.1f |" % v, self.text)
        gain = t["shmm16"] - old
        n = self.real["T0"]["n_sequences"]
        self.assertEqual(n, 5801)
        self.assertIn("gained %.1f nats, %.4f nats per sequence" % (gain, gain / n), self.text)

    def test_reproduction(self):
        r = self.real["repro"]
        self.assertTrue(r["ok"])
        self.assertEqual(r["n_compared"], 9)
        self.assertEqual(len(r["rows"]), 9)
        for row in r["rows"].values():
            self.assertEqual(row["rel_diff"], 0.0)
        self.assertTrue(self.g["repro_ok"])

    def test_comparison_table(self):
        rows = (("PCFG vs best n-gram", "vs_ngram"),
                ("PCFG vs best strong HMM", "vs_strong_hmm"),
                ("strong HMM vs best n-gram", "strong_hmm_vs_ngram"))
        for label, key in rows:
            c = self.s[key]
            m = "%.4f" % c["mean_elld"] if c["mean_elld"] < 0 else "%+.4f" % c["mean_elld"]
            line = "| %s | %.2f | %s | %.2f |" % (label, c["F"], m, c["p_t_folds"])
            self.assertIn(line, self.text, key)

    def test_worlds_and_r2(self):
        ws = self.worlds["worlds"]
        self.assertEqual(len(ws), 22)
        self.assertEqual(self.worlds["n_worlds"], 22)
        self.assertEqual(self.worlds["stopped"], "time budget")
        self.assertEqual(self.worlds["generators"]["h2_K"], 8)
        real_d = self.s["vs_regular"]["mean_elld"]
        counts = {}
        for fam in ("H2", "B", "P"):
            d = [w["vs_regular_mean_elld"] for w in ws if w["family"] == fam
                 and math.isfinite(w["vs_regular_mean_elld"])]
            f = [w["vs_regular_F"] for w in ws if w["family"] == fam]
            counts[fam] = len(d)
            g = self.g["families"][fam]
            self.assertEqual(g["n"], len(d))
            self.assertAlmostEqual(g["D_median"], _median(d), places=12)
            self.assertAlmostEqual(g["D_q95"], _q95(d), places=12)
            share = sum(1 for x in d if x >= real_d) / float(len(d))
            self.assertAlmostEqual(g["share_D_ge_real"], share, places=12)
            self.assertAlmostEqual(g["F_median"], _median(f), places=12)
            line = "| %s | %d | %.4f | %.4f | %.3f | %.2f |" % (
                FAMILY_LABEL[fam], len(d), _median(d), _q95(d), share, _median(f))
            self.assertIn(line, self.text, fam)
        self.assertEqual(counts, {"H2": 8, "B": 7, "P": 7})
        self.assertLess(min(counts.values()), 10)
        self.assertEqual(self.g["R2"], "INSUFFICIENT_WORLDS")
        reg = [w["vs_regular_mean_elld"] for w in ws if w["family"] in ("H2", "B")]
        pcfg = [w["vs_regular_mean_elld"] for w in ws if w["family"] == "P"]
        self.assertEqual(len(reg), 15)
        self.assertLess(max(reg), real_d)
        self.assertGreater(min(pcfg), real_d)
        self.assertIn("(D %.4f, against %.4f for the real data)" % (max(reg), real_d), self.text)
        b_best = [w["best_regular"] for w in ws if w["family"] == "B"]
        self.assertEqual(b_best.count("ng6"), 6)
        self.assertEqual(b_best.count("ng5"), 1)

    def test_sequences(self):
        lc = self.real["T0"]["length_counts"]
        self.assertEqual(sum(lc.values()), 5801)
        self.assertEqual("%.0f" % (100.0 * lc["1"] / 5801), "73")
        self.assertEqual(max(int(k) for k in lc), 9)

    def test_forecasts_and_brier(self):
        got = {f["id"]: f for f in self.g["forecasts"]}
        graded = []
        for fid, p in FORECASTS:
            f = got[fid]
            self.assertAlmostEqual(f["prior"], p, places=12)
            o = f["outcome"]
            if o is None:
                self.assertIn("| %s |" % fid, self.text)
                self.assertIn("| %.2f | ungraded | - |" % p, self.text)
                continue
            b = (p - (1.0 if o else 0.0)) ** 2
            graded.append(b)
            self.assertIn("| %.2f | %s | %.4f |" % (p, "true" if o else "false", b), self.text, fid)
        self.assertEqual(len(graded), 6)
        mean = sum(graded) / len(graded)
        self.assertAlmostEqual(mean, self.g["mean_brier"], places=12)
        self.assertIn("Mean Brier **%.3f** over 6 graded" % mean, self.text)
        s8 = self.s["vs_regular"]["F"] <= 0.55
        self.assertEqual(got["S8"]["outcome"], s8)
        s3 = self.s["totals"]["shmm16"] >= self.s["totals"]["ng4"]
        self.assertEqual(got["S3"]["outcome"], s3)


if __name__ == "__main__":
    unittest.main()
