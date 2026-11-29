# Amendment 2: a strong regular baseline (registered 2026-11-29, before any model is fitted)

MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents working in his name; no human expert
has checked this plan. Text CC BY 4.0, code Apache-2.0.

Registered before the job runs. The job's gate ([gate_strong.py](gate_strong.py)) refuses to fit
any model until this file, [strong_regular.py](strong_regular.py),
[test_strong_regular.py](test_strong_regular.py) and the gate itself are public on `main` and
identical to the job's copies.

## Why

The registered test ([PREREG.md](PREREG.md), reading [READING-RECURSION.md](READING-RECURSION.md))
graded NOT_DIAGNOSTIC: regular HMM worlds give the PCFG the published share of winning folds in
56 of 60 cases. One registered sub-result went the other way: **T3 = PCFG_BEYOND_HMM**. On the
real marmoset calls the PCFG beat our best HMM by +0.0334 nats per sequence (fold t-test p 0.023,
16 of 20 folds). Our reading argued, from numbers outside the registered rule, that this reflects
a weak HMM baseline rather than structure beyond regular. That argument is now the open point,
and the registered real run's own totals support it (results/real/real_results.json, held-out
log-likelihood summed over 5,801 sequences):

| model | total |
|---|---|
| HMM, 6 states | -14668.3 |
| HMM, 8 states (largest in the grid, and the one selected) | -14339.4 |
| PCFG, 12 non-terminals (selected) | -14145.5 |
| Kneser-Ney 4-gram (selected n-gram; also a regular model) | -14130.0 |

The selected HMM sat at the edge of its grid and was still improving fast, each fitted from one
random start. And a regular model of another kind, the 4-gram, already beats the PCFG in total.
So two questions remain, and this amendment answers both:

1. **R1.** Does the PCFG still beat an HMM fitted properly (more states, several EM restarts)?
2. **R2 (the one that matters for the claim).** Is the PCFG's held-out advantage over the
   **best regular model of any kind** (best n-gram or best strong HMM) larger than what
   regular sources of the same size produce, when every world goes through the identical
   strong pipeline?

Closest prior work: Morita and Koda 2019 ([R Soc Open Sci, PMC6689648](https://pmc.ncbi.nlm.nih.gov/articles/PMC6689648/))
found that a PCFG did not predict held-out gibbon song better than an HMM, and Morita et al.
2020 ([R Soc Open Sci 7:192069](https://doi.org/10.1098/rsos.192069)) argued that likelihood
gives PCFGs no clear edge on animal sequences. Neither tests the 2026 marmoset claim of Nitschke
et al. ([bioRxiv 10.64898/2026.09.19.752870](https://www.biorxiv.org/content/10.64898/2026.09.19.752870v1)),
and neither calibrates the comparison on simulated regular worlds. Web searches on 2026-11-29
found no re-analysis of the preprint and no strong-baseline (multi-restart) comparison on these
data.

## What runs (job recursion-strong-v1, MV2's own runner on the Inspiron)

Code and numbers of the registered run are taken unchanged from commit
`4cc00a5fbe25737d6fd048bbbe4fb49088ca8e30` (grammars.py, recursion_test.py, fetch_data.py,
results/real/real_results.json), downloaded by the gate. Data: Bosshard et al.'s public OSF table,
checked against its registered size, MD5 and SHA-256 by fetch_data.py; not redistributed.

Steps: gate; data fetch; unit tests (`python -m unittest -v test_strong_regular`); self-test on
tiny synthetic data; `real`; `worlds`; `grade`.

**Same as registered:** coding of the calls (5,801 sequences, 7 types), the 20-fold split and
per-fold seeds (seed 20261125), Kneser-Ney n-grams of order 1 to 6, the primary PCFG grid
(6 and 12 non-terminals, pseudo-count 0.01, 300 EM steps, same seeds), selection of each
family's setting by total held-out log-likelihood, and the fold statistics (`fold_stats`).

**New: strong HMM family.** For each fold and each K in {8, 12, 16}: 4 EM runs from different
random starts (restart 0 uses the registered seed), at most 400 steps each, tolerance 1e-6,
pseudo-count 0.01. The run with the highest **training** log-likelihood is kept (held-out data
never choose a restart). K is chosen by total held-out log-likelihood, as before.

**Best regular model:** the setting with the highest total held-out log-likelihood among all
n-gram orders and all strong HMMs.

**Reproduction gate (real run).** The recomputed totals of the n-grams (orders 1 to 6), the
single-start 8-state HMM and both primary PCFGs must equal the registered totals within relative
difference 1e-6. If not, every grade below is reported as DESCRIPTIVE.

**Simulated worlds** (same size as the real data, 5,801 sequences, maximum length 12; seeds
20261125 + 300000 + 1000 x family + world, so none are reused from the registered jobs). Each
world goes through the identical strong pipeline.
- **H2 (regular):** an HMM fitted to all real calls with the strong procedure, K in
  {4, 6, 8, 10, 12, 16} chosen by BIC.
- **B (regular, finite):** bootstrap of the real sequences.
- **P (context-free, power check):** the registered PCFG generator (6 non-terminals).

Up to 16 worlds per family, interleaved (H2, B, P, H2, ...), 2 workers, stopping after a
600-minute budget. At least 10 worlds per family are needed for R2.

## Statistics and decision rules

D = mean held-out difference, PCFG minus the baseline, in nats per sequence; F = share of the 20
folds with D > 0; p = fold-level t-test.

- **R1:** PCFG_STILL_BEYOND_HMM if D(PCFG vs best strong HMM) > 0 and p < 0.05; otherwise
  STRONG_HMM_MATCHES.
- **R2**, with D_reg = D(PCFG vs best regular):
  - INSUFFICIENT_WORLDS if any family has fewer than 10 worlds;
  - else STRONG_PIPELINE_UNDERPOWERED if the median D_reg of family P is not above the larger
    of the 95th percentiles of D_reg in H2 and B (the test could not see a real context-free
    source);
  - else EDGE_BEYOND_REGULAR if the real D_reg is above the 95th percentile of D_reg in **both**
    H2 and B, **and** its p < 0.05;
  - else NO_EDGE_BEYOND_REGULAR.

EDGE_BEYOND_REGULAR would be the first calibrated evidence on these data that the PCFG captures
something no regular model we can fit does, and we would report it as support for the preprint's
marmoset claim. NO_EDGE_BEYOND_REGULAR would mean the marmoset data show no held-out advantage
for a recursive grammar beyond what regular sources of this size produce.

Descriptive (not graded): share of regular worlds whose D_reg and F_reg reach the real values;
median D(PCFG vs strong HMM) per family; the restart chosen and training log-likelihoods per fold.

## Forecasts (graded by strong_regular.py)

| id | forecast | prior |
|---|---|---|
| S1 | best strong HMM has more than 8 states | 0.80 |
| S2 | R1 = STRONG_HMM_MATCHES | 0.65 |
| S3 | best strong HMM total held-out log-likelihood >= best n-gram's | 0.45 |
| S4 | best regular model is an n-gram | 0.55 |
| S5 | R2 = NO_EDGE_BEYOND_REGULAR | 0.80 |
| S6 | power check passes | 0.70 |
| S7 | reproduction gate passes | 0.85 |
| S8 | real F against the best regular model <= 0.55 | 0.75 |

## Outputs

`real_strong.json`, `worlds_strong.json` (rewritten after every world), `grade_strong.json`,
`GRADE-STRONG.md`, `gate_strong.json`. They will be committed under `results/strong/` with a
reading (READING-STRONG.md). The registered headline of the original test (NOT_DIAGNOSTIC) is
not changed by this amendment; R1 updates the T3 reading, and R2 is a new registered result.

## Limits known in advance

- Our strong HMM is still only a sample of the regular class: EM with 4 restarts can miss the best
  HMM. A NO_EDGE result does not need the best one; an EDGE result would be open to this caveat.
- The PCFG is fitted from one start, as registered; giving only the regular side restarts is
  deliberate (the claim is that no regular model explains the data as well).
- Only the marmoset data are public; nothing here tests the bonobo or olive colobus data.
- The job runs on MV2's own machine, not the sealed MV2-Compete container.
