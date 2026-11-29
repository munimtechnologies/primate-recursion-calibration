# Reading the primate-recursion-calibration result (graded 2026-11-28, machine grade checked 2026-11-29)

MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents working in his name; no human expert
has checked this reading. Text CC BY 4.0, code Apache-2.0.

**Registered headline: NOT_DIAGNOSTIC (calibration CONTROL_OK).** On the public common-marmoset
data, the fold pattern that Nitschke et al. (2026, bioRxiv
[10.64898/2026.09.19.752870](https://www.biorxiv.org/content/10.64898/2026.09.19.752870v1)) read
as "parts of the data best captured by supra-regular recursive grammars" is what purely regular
sources produce at this sample size. Simulated call sequences drawn from a hidden Markov model (a
probabilistic regular grammar) fitted to the same calls give the PCFG the edge in at least as many
cross-validation folds as the real data do in 56 of 60 worlds. Our n-gram control behaves as the
authors' own false-positive check did (median F 0.15), so the pipeline does not simply favour the
grammar.

Plan: [PREREG.md](PREREG.md) (registered 2026-11-25, before any model was fitted to these data).
Grading code: [grade.py](grade.py) and [test_grade.py](test_grade.py), committed 2026-11-25 before
any job output existed.

## Jobs and files

| job | where | output |
|---|---|---|
| recursion-worlds-a-v1 (seed offset 0) | MV2-Compete sealed container, Dell, 2026-11-26 07:27-12:46 UTC | [results/worlds-a/worlds_results.json](results/worlds-a/worlds_results.json), 120 worlds |
| recursion-worlds-b-v1 (seed offset 100000) | MV2-Compete sealed container | [results/worlds-b/worlds_results.json](results/worlds-b/worlds_results.json), 120 worlds |
| recursion-real-v1 | MV2's own runner on the Inspiron (Ubuntu), 2026-11-28 16:02-17:16 UTC; same code (SHA-256 of every file in [results/real/run-log.txt](results/real/run-log.txt)), pins (numpy 2.1.3, scipy 1.14.1) and seed (20261125); not the sealed container | [results/real/real_results.json](results/real/real_results.json) |
| machine grade | [fetch_and_grade.py](fetch_and_grade.py) on the Dell, 2026-11-28 ~22:55 UTC: downloaded grade.py, test_grade.py and the three result files from this repository (SHA-256 in the manifest), ran grade.py's 7 unit tests (all passed), then graded | [results/grade/grade_results.json](results/grade/grade_results.json), [results/grade/GRADE-RECURSION.md](results/grade/GRADE-RECURSION.md), [results/grade/inputs_manifest.json](results/grade/inputs_manifest.json) |

All 29 unit tests passed before the real-data run; the OSF file matched its registered size and
MD5. The grade was first computed by hand from the three committed files
([results/grade/hand_grade.json](results/grade/hand_grade.json)).

**Machine grade agrees with the hand grade in every registered number.** Headline NOT_DIAGNOSTIC,
calibration CONTROL_OK, T3 PCFG_BEYOND_HMM, 240 worlds pooled; family medians B 0.325, G 0.15,
H 0.65, P 0.90; shares of worlds at or above the real F 0.033, 0.000, 0.933, 1.000; all eleven
forecast outcomes and the mean Brier score 0.355. Nothing in this reading needed correcting.

## Simulated worlds (both jobs pooled; F = share of 20 folds in which the PCFG beats the best n-gram)

| family | source | worlds | median F | 5% to 95% (machine) | share F >= 0.25 | share F >= real F (0.55) |
|---|---|---|---|---|---|---|
| B | bootstrap of the real sequences (finite, so regular) | 60 | 0.325 | 0.148 to 0.500 | 0.85 | 0.033 (2 of 60) |
| H | HMM fitted to the real calls (K = 7 by BIC; regular, not an n-gram) | 60 | 0.65 | 0.500 to 0.850 | 1.00 | 0.933 (56 of 60) |
| G | Kneser-Ney trigram fitted to the real calls (the kind of source the authors checked) | 60 | 0.15 | 0.048 to 0.300 | 0.20 | 0.000 (0 of 60) |
| P | PCFG fitted to the real calls (genuinely context-free) | 60 | 0.90 | 0.798 to 1.000 | 1.00 | 1.000 (60 of 60) |

Headline rule: a counted regular family (B or H) with median F >= 0.25 gives NOT_DIAGNOSTIC. Both
qualify. Control G has median F 0.15 (<= 0.25), so no MODEL_UNCALIBRATED flag.

## Real marmoset data

5,801 sequences, 8,460 calls, 7 call types (the preprint lists 5,800 and 6; see Limits). Best
settings by total held-out log-likelihood: 4-gram, 8-state HMM, 12-non-terminal PCFG.

| comparison | F | F if folds were random | mean ELLD (nats per sequence) | fold t-test p | Cochran's Q p |
|---|---|---|---|---|---|
| PCFG vs best n-gram (primary) | 0.55 | 0.40 | -0.0027 | 0.59 | 0.0020 |
| PCFG vs best HMM (T3) | 0.80 | 0.95 | +0.0334 | 0.023 | 1.3e-12 |
| HMM vs best n-gram | 0.10 | 0.04 | -0.0361 | 0.0068 | 2.3e-5 |
| PCFG vs n-gram, per-sequence max (T4) | 0.00 | 0.00 | -0.1135 | 6.8e-15 | 0.59 |

On average the PCFG and the 4-gram predict held-out marmoset sequences equally well (difference
0.0027 nats per sequence, against the n-gram's favour).

**T3 (registered reading): PCFG_BEYOND_HMM.** The PCFG beats our best HMM on the real data (mean
+0.033 nats, p 0.023). This does not rescue the claim, and we say why from numbers that were not
part of the registered rule (descriptive): the PCFG also beats the best fitted HMM in the
regular worlds, in the HMM-generated family H (median vs-HMM F 0.40 and 0.45 in the two jobs,
0.45 pooled by the machine grade; mean ELLD about +0.02) and still more in the bootstrap family B
(median 0.95, mean about +0.05). Our HMMs, fitted by EM from one start, are a weaker regular
baseline than the PCFG, so "PCFG beats HMM" also appears when the source is regular.

**T2.** Fold heterogeneity is real in the data (Cochran's Q p 0.002), against our 0.85 prior that
it would not be. Descriptive check: in the 60 regular worlds of job a (families B and G), Q fell at
or below 0.05 in 11 (18%) and at or below 0.002 in 4, so this statistic is itself loose at this
sample size and is not evidence of "parts".

## Predictions, graded

| id | prediction | prior | outcome | Brier |
|---|---|---|---|---|
| P1 | T0 coding gives n = 5800 and c = 6 | 0.80 | false (5801, 7) | 0.6400 |
| P2 | real F (vs n-gram) in [0.25, 0.75] | 0.45 | true (0.55) | 0.3025 |
| P3 | control G: median F <= 0.15 | 0.65 | true (0.15) | 0.1225 |
| P4 | HMM family H: median F >= 0.25 | 0.50 | true (0.65) | 0.2500 |
| P5 | bootstrap family B: median F >= 0.25 | 0.45 | true (0.325) | 0.3025 |
| P6 | headline NOT_DIAGNOSTIC | 0.55 | true | 0.2025 |
| P7 | T3: HMM_MATCHES_OR_BEATS | 0.60 | false (PCFG_BEYOND_HMM) | 0.3600 |
| P8 | T2: Cochran's Q p > 0.05 | 0.85 | false (0.0020) | 0.7225 |
| P9 | power family P: median F >= 0.5 | 0.55 | true (0.90) | 0.2025 |
| P10 | real F under selection B >= under selection A | 0.80 | false (0.00 vs 0.55) | 0.6400 |
| P11 | real abs(mean ELLD) vs n-gram < 0.05 | 0.60 | true (0.0027) | 0.1600 |

Mean Brier 0.355 over 11 (sum 3.905): worse than a coin-flip forecaster (0.25). Our four worst
misses were T0 (P1), fold heterogeneity (P8), the per-sequence-max selection (P10) and T3 (P7).

## What it means

The preprint's marmoset evidence, as far as public data allow it to be checked, does not separate
supra-regular from regular sources: a regular grammar fitted to the same calls makes the PCFG win
"about half the folds" or more almost every time (56 of 60). The test does have power: a genuine
context-free source gives F around 0.90 in every world, far above the real 0.55. The theory that
PCFG distributions differ from n-gram distributions (Krapp and Nitschke 2026, arXiv:2609.23567)
is not in question; the gap is that n-grams are not the whole regular class, and the false-positive
check in the preprint simulated only n-gram sources. This fits earlier warnings that held-out
likelihood gives PCFGs no clear edge over regular models on animal sequences (Morita and Koda 2020,
[R Soc Open Sci 7:192069](https://doi.org/10.1098/rsos.192069)).

## Limits

- Our estimators are not the authors' code (our Kneser-Ney, MAP EM, a smaller grammar grid and
  fewer epochs). T0 did not reproduce their coding: we read 5,801 sequences and 7 call types, they
  report 5,800 and 6. The control family shows our pipeline does not flag n-gram sources.
- Only the marmoset data are public; nothing here tests the bonobo or olive colobus data.
- NOT_DIAGNOSTIC does not show marmoset calls are regular; it shows this test cannot tell.
- The real-data job ran on MV2's own runner, not the sealed container. A queued sealed copy will be
  compared when it finishes (same seed, so the numbers should match).
- Scoop check 2026-11-29 ~00:15 UTC (web search for a reanalysis, critique or reply to the
  preprint): none found.
- No author of the preprint has been contacted.
