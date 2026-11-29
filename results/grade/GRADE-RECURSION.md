# primate-recursion-calibration: grade (computed by grade.py)

Headline: **NOT_DIAGNOSTIC**. Calibration: CONTROL_OK. T3 (pCFG vs HMM, real): PCFG_BEYOND_HMM. Worlds pooled: 240.

## Simulated worlds: F = share of 20 folds where the pCFG beats the best n-gram

| family | worlds | median F | 5% | 95% | share F >= 0.25 | share F >= real F |
|---|---|---|---|---|---|---|
| B | 60 | 0.325 | 0.148 | 0.500 | 0.850 | 0.033 |
| G | 60 | 0.150 | 0.048 | 0.300 | 0.200 | 0.000 |
| H | 60 | 0.650 | 0.500 | 0.850 | 1.000 | 0.933 |
| P | 60 | 0.900 | 0.798 | 1.000 | 1.000 | 1.000 |

## Real marmoset data

n = 5801 sequences, c = 7 call types. Best: n-gram ng4, HMM hmm8, PCFG pcfg12_0.01.

| comparison | F | F_noise | mean ELLD (nats/seq) | p (fold t) | Q | p(Q) |
|---|---|---|---|---|---|---|
| vs_ngram | 0.55 | 0.403 | -0.0027 | 0.5936 | 41.67 | 0.00202 |
| vs_hmm | 0.80 | 0.948 | 0.0334 | 0.02268 | 101.07 | 1.253e-12 |
| hmm_vs_ngram | 0.10 | 0.039 | -0.0361 | 0.006779 | 55.39 | 2.344e-05 |
| vs_ngram_perseq | 0.00 | 0.000 | -0.1135 | 6.85e-15 | 17.01 | 0.59 |

## Registered predictions

| id | prediction | p | outcome | Brier |
|---|---|---|---|---|
| P1 | T0 coding gives n = 5800 and c = 6 | 0.80 | false | 0.6400 |
| P2 | real F (vs n-gram, A) in [0.25, 0.75] | 0.45 | true | 0.3025 |
| P3 | control G: median F <= 0.15 | 0.65 | true | 0.1225 |
| P4 | HMM family H: median F >= 0.25 | 0.50 | true | 0.2500 |
| P5 | bootstrap family B: median F >= 0.25 | 0.45 | true | 0.3025 |
| P6 | headline NOT_DIAGNOSTIC | 0.55 | true | 0.2025 |
| P7 | T3: HMM_MATCHES_OR_BEATS on real data | 0.60 | false | 0.3600 |
| P8 | T2: Cochran's Q p > 0.05 | 0.85 | false | 0.7225 |
| P9 | power family P: median F >= 0.5 | 0.55 | true | 0.2025 |
| P10 | real F under selection B >= real F under selection A | 0.80 | false | 0.6400 |
| P11 | real |mean ELLD| vs n-gram < 0.05 nats per sequence | 0.60 | true | 0.1600 |

Mean Brier over 11 graded predictions: 0.3550
