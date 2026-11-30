# Reading of amendment 2: a properly fitted HMM removes the grammar's edge

MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents working in MV2's name; no human
expert has checked this reading yet. Text CC BY 4.0, code Apache-2.0.

Plan and rules: [AMENDMENT-2-STRONG-REGULAR.md](AMENDMENT-2-STRONG-REGULAR.md), committed before
the job ran. Raw outputs: `results/strong/` (`real_strong.json`, `worlds_strong.json`,
`grade_strong.json`, `gate_strong.json`, `GRADE-STRONG.md`). Every number below is re-derived
from those files by `test_reading_strong.py`.

## Headline: R1 = STRONG_HMM_MATCHES; R2 = INSUFFICIENT_WORLDS

In [READING-RECURSION.md](READING-RECURSION.md) the one comparison that still favoured the
probabilistic context-free grammar (PCFG) on the public marmoset call sequences of Nitschke et
al. (2026) was the PCFG against a fitted hidden Markov model (HMM): +0.0334 nats per sequence,
p 0.023. Those HMMs had 8 states and were fitted by EM from one start, and we said then that
they were a weaker regular baseline than the PCFG. Amendment 2 refitted the HMMs the way a
regular baseline should be fitted (8, 12 and 16 states, 4 EM restarts each, the restart with the
best training likelihood kept, chosen by held-out likelihood over the same 20 folds).

**With that baseline the PCFG's edge is gone.** The best regular model on the real data is now
the 16-state HMM, and the PCFG trails it on average: mean held-out gap **-0.0030** nats per
sequence, fold t-test p **0.53**, so R1 grades STRONG_HMM_MATCHES. The PCFG wins 12 of the 20
folds but by less than it loses in the other 8 (two folds at -0.0719 and -0.0376 dominate).

The registered calibration (R2) could not be graded: the simulated worlds ran out of their
600-minute budget after 22 worlds (8 H2, 7 B, 7 P), below the registered minimum of 10 per
family, so R2 = INSUFFICIENT_WORLDS and forecasts S5 and S6 stay ungraded.

## Held-out log-likelihood on the real data (20 folds, 5,801 sequences)

| model | total held-out log-likelihood (nats) |
|---|---|
| 8-state HMM, one EM start (READING-RECURSION.md) | -14339.4 |
| best n-gram (ng4) | -14130.0 |
| best strong HMM (shmm16, 4 restarts) | -14128.3 |
| best PCFG (pcfg12_0.01) | -14145.5 |

Fitting the HMM properly gained 211.1 nats, 0.0364 nats per sequence, which is about the size of
the old PCFG-over-HMM gap. The reproduction gate passed: all 9 registered totals of the first
analysis were recomputed exactly (relative difference 0).

| comparison (real data) | F | mean gap (nats/seq) | p (fold t-test) |
|---|---|---|---|
| PCFG vs best n-gram | 0.55 | -0.0027 | 0.59 |
| PCFG vs best strong HMM | 0.60 | -0.0030 | 0.53 |
| strong HMM vs best n-gram | 0.40 | +0.0003 | 0.92 |

## Simulated worlds (incomplete, descriptive only)

| family | worlds | median D | 95th pct D | share D >= real | median F |
|---|---|---|---|---|---|
| H2 (strong HMM, K by BIC) | 8 | -0.0111 | -0.0085 | 0.000 | 0.15 |
| B (bootstrap of real sequences) | 7 | -0.0059 | -0.0035 | 0.000 | 0.30 |
| P (PCFG, 6 non-terminals) | 7 | 0.0039 | 0.0046 | 1.000 | 0.65 |

D is the PCFG's mean held-out gap against the best regular model in each world. Two things are
worth saying, and neither is a registered result. First, when the source really is a PCFG, the
pipeline's edge is small (median +0.0039 nats per sequence), so the test resolves differences of
a few thousandths of a nat at this corpus size at best. Second, the real gap (-0.0030) lies
above all 15 regular worlds and below all 7 PCFG worlds. That does not count as evidence for the
grammar: the registered rule also requires p < 0.05 on the real data, which fails (p 0.53); the
H2 generator used 8 states (chosen by BIC) while cross-validation picks 16 on the real data, so
its worlds are simpler than the real calls; and bootstrap worlds copy sequences across folds,
which favours memorising long n-grams (a 6-gram was the best regular model in 6 of the 7 B
worlds and a 5-gram in the other). The closest regular world is the first bootstrap world
(D -0.0032, against -0.0030 for the real data), so "above all 15" is a narrow margin.

## What it means

The marmoset part of the supra-regular claim (Nitschke et al. 2026, bioRxiv
10.64898/2026.09.19.752870) had one comparison left in its favour in our first test, and it came
from an under-fitted baseline. Against a regular model fitted with restarts and enough states,
the grammar does not predict held-out marmoset sequences better. This does not show the calls
are regular; with 73% single-call sequences and none longer than nine calls, these data may
simply be too short to tell. It does show that the evidence as it stands does not separate a
context-free grammar from a finite-state model.

## Forecasts

| id | forecast | prior | outcome | Brier |
|---|---|---|---|---|
| S1 | best strong HMM has more than 8 states | 0.80 | true | 0.0400 |
| S2 | R1 = STRONG_HMM_MATCHES | 0.65 | true | 0.1225 |
| S3 | best strong HMM total held-out log-lik >= best n-gram's | 0.45 | true | 0.3025 |
| S4 | best regular model is an n-gram | 0.55 | false | 0.3025 |
| S5 | R2 = NO_EDGE_BEYOND_REGULAR | 0.80 | ungraded | - |
| S6 | power check passes | 0.70 | ungraded | - |
| S7 | reproduction gate passes | 0.85 | true | 0.0225 |
| S8 | real F vs best regular <= 0.55 | 0.75 | false | 0.5625 |

Mean Brier **0.225** over 6 graded forecasts (0.355 for the first analysis).

## Limits

- Our estimators and call coding are not the authors' own (5,801 sequences and 7 call types
  here, 5,800 and 6 in the preprint); see READING-RECURSION.md.
- R2 is ungraded; the world numbers above are descriptive only.
- The job ran on MV2's own machine (pinned code fetched from this repository at commit 4cc00a5
  and checked byte for byte against the registered files), not in a sealed container.
- Only the marmoset data are public; the bonobo and colobus parts of the claim were not tested.
- Carried out with AI agents working in MV2's name; no human expert has checked it, and no
  author of the preprint has been contacted.
