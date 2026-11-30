# Amendment 2 grade: strong regular baseline (job output)

Made with AI agents working in MV2's name (MV2, Munim, Inc.); no human expert has checked this output.

| item | value |
|---|---|
| R1 (PCFG vs strong HMM) | STRONG_HMM_MATCHES |
| R2 (PCFG vs best regular, calibrated) | INSUFFICIENT_WORLDS |
| reproduction gate | True |
| grade status | REGISTERED |
| best_ngram | ng4 |
| best_strong_hmm | shmm16 |
| best_pcfg | pcfg12_0.01 |
| best_regular | shmm16 |
| real vs_ngram: F; mean ELLD; p | 0.55; -0.0026720765584532296; 0.5936029884922911 |
| real vs_strong_hmm: F; mean ELLD; p | 0.6; -0.002967955021143222; 0.5315965129702936 |
| real vs_regular: F; mean ELLD; p | 0.6; -0.002967955021143222; 0.5315965129702936 |
| real strong_hmm_vs_ngram: F; mean ELLD; p | 0.4; 0.0002958784626899934; 0.9241891407158567 |

| family | worlds | median D | q95 D | share D >= real | median F | share F >= real | median D vs strong HMM |
|---|---|---|---|---|---|---|---|
| H2 | 8 | -0.0111 | -0.0085 | 0.000 | 0.150 | 0.000 | -0.011057839700017046 |
| B | 7 | -0.0059 | -0.0035 | 0.000 | 0.300 | 0.000 | 0.003654851118962052 |
| P | 7 | 0.0039 | 0.0046 | 1.000 | 0.650 | 0.857 | 0.0038667383491362973 |

| id | forecast | prior | outcome | Brier |
|---|---|---|---|---|
| S1 | best strong HMM has more than 8 states | 0.80 | True | 0.0400 |
| S2 | R1 = STRONG_HMM_MATCHES | 0.65 | True | 0.1225 |
| S3 | best strong HMM total held-out log-lik >= best n-gram's | 0.45 | True | 0.3025 |
| S4 | best regular model is an n-gram | 0.55 | False | 0.3025 |
| S5 | R2 = NO_EDGE_BEYOND_REGULAR | 0.80 | None | - |
| S6 | power check passes (median D in P worlds > both regular q95) | 0.70 | None | - |
| S7 | reproduction gate passes | 0.85 | True | 0.0225 |
| S8 | real F vs best regular <= 0.55 | 0.75 | False | 0.5625 |

Mean Brier: 0.22541666666666668 over 6 graded.
