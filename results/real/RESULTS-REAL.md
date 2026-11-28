# primate-recursion-calibration: real marmoset data (job output)

T0: 5801 sequences, 7 call types (published 5800 / 6): False

Best settings (selection by total held-out log-likelihood): n-gram ng4, HMM hmm8, PCFG pcfg12_0.01

| comparison | F (share of folds pCFG better) | F_noise | mean ELLD (nats/seq) | p (fold t) | Q | p(Q) |
|---|---|---|---|---|---|---|
| vs_ngram | 0.55 | 0.4027 | -0.0027 | 0.5936 | 41.67 | 0.00202 |
| vs_hmm | 0.80 | 0.9485 | 0.0334 | 0.02268 | 101.1 | 1.253e-12 |
| hmm_vs_ngram | 0.10 | 0.039 | -0.0361 | 0.006779 | 55.39 | 2.344e-05 |
| vs_ngram_perseq | 0.00 | 0 | -0.1135 | 6.85e-15 | 17.01 | 0.59 |
| vs_hmm_perseq | 0.00 | 0 | -0.1653 | 4.505e-13 | 43.38 | 0.001194 |

Totals: hmm1 -17874.2, hmm2 -16312.9, hmm3 -15740.3, hmm4 -15255.1, hmm6 -14668.3, hmm8 -14339.4, ng1 -22242.4, ng2 -15351.8, ng3 -14209.2, ng4 -14130.0, ng5 -14147.8, ng6 -14148.0, pcfg12_0.01 -14145.5, pcfg6_0.01 -14609.7
