# R2 experiment summary

Release gate: **PASS**

Counts describe archived seed/sample evaluations. Unique graph counts are reported separately. Seed ranges are descriptive; no iid confidence intervals or p-values are calculated. Padding repetitions are averaged within a sample and are not independent evaluation graphs.

`base_pass_sample_ids.csv` lists each system/seed/protocol/sample whose undeleted base state passes at the 100-iteration limit. Rows are evaluation identities; sample IDs can recur across seeds. The base-pass outcome tables use the matching IDs from this list as their denominator.

## Base states at 100 iterations

| system | protocol | n | unique_graph_n | pass_n | PFR | island_n | non_converged_n | voltage_n | seed_PFR_min | seed_PFR_max |
|---|---|---|---|---|---|---|---|---|---|---|
| ieee24 | outage_public | 1000 | 901 | 943 | 0.9430 | 34 | 14 | 9 | 0.9300 | 0.9600 |
| ieee24 | public | 1000 | 901 | 1000 | 1.0000 | 0 | 0 | 0 | 1.0000 | 1.0000 |
| ieee24 | reconstructed | 1000 | 901 | 962 | 0.9620 | 34 | 0 | 4 | 0.9500 | 0.9700 |
| ieee39 | outage_public | 520 | 154 | 464 | 0.8923 | 56 | 0 | 0 | 0.8750 | 0.9231 |
| ieee39 | public | 520 | 154 | 520 | 1.0000 | 0 | 0 | 0 | 1.0000 | 1.0000 |
| ieee39 | reconstructed | 520 | 154 | 464 | 0.8923 | 56 | 0 | 0 | 0.8750 | 0.9231 |
| uk | outage_public | 1000 | 842 | 1000 | 1.0000 | 0 | 0 | 0 | 1.0000 | 1.0000 |
| uk | public | 1000 | 842 | 1000 | 1.0000 | 0 | 0 | 0 | 1.0000 | 1.0000 |
| uk | reconstructed | 1000 | 842 | 1000 | 1.0000 | 0 | 0 | 0 | 1.0000 | 1.0000 |

## Fixed-five outcomes on each shared base-pass subset

| system | protocol | method | n | unique_graph_n | pass_n | PFR | shared_base_pass_n | missing_common_samples_n | delta_PFR_seed_mean |
|---|---|---|---|---|---|---|---|---|---|
| ieee24 | outage_public | SEP | 943 | 850 | 0 | 0.0000 | 943 | 0 | -0.4017 |
| ieee24 | outage_public | absPQ | 943 | 850 | 0 | 0.0000 | 943 | 0 | -0.4017 |
| ieee24 | outage_public | absQ | 943 | 850 | 0 | 0.0000 | 943 | 0 | -0.4017 |
| ieee24 | outage_public | gnnexplainer | 943 | 850 | 184 | 0.1951 | 943 | 0 | -0.2060 |
| ieee24 | outage_public | gradcam | 943 | 850 | 46 | 0.0488 | 943 | 0 | -0.3525 |
| ieee24 | outage_public | gsat | 569 | 536 | 6 | 0.0105 | 943 | 374 | -0.3969 |
| ieee24 | outage_public | pgexplainer | 943 | 850 | 0 | 0.0000 | 943 | 0 | -0.4017 |
| ieee24 | outage_public | random | 943 | 850 | 379 | 0.4019 | 943 | 0 | 0 |
| ieee24 | outage_public | subgraphx | 190 | 190 | 11 | 0.0579 | 943 | 753 | -0.3263 |
| ieee24 | public | SEP | 1000 | 901 | 2 | 0.0020 | 1000 | 0 | -0.5430 |
| ieee24 | public | absPQ | 1000 | 901 | 0 | 0.0000 | 1000 | 0 | -0.5450 |
| ieee24 | public | absQ | 1000 | 901 | 2 | 0.0020 | 1000 | 0 | -0.5430 |
| ieee24 | public | gnnexplainer | 1000 | 901 | 294 | 0.2940 | 1000 | 0 | -0.2510 |
| ieee24 | public | gradcam | 1000 | 901 | 94 | 0.0940 | 1000 | 0 | -0.4510 |
| ieee24 | public | gsat | 600 | 565 | 49 | 0.0817 | 1000 | 400 | -0.4650 |
| ieee24 | public | pgexplainer | 1000 | 901 | 6 | 0.0060 | 1000 | 0 | -0.5390 |
| ieee24 | public | random | 1000 | 901 | 545 | 0.5450 | 1000 | 0 | 0 |
| ieee24 | public | subgraphx | 200 | 200 | 13 | 0.0650 | 1000 | 800 | -0.4550 |
| ieee24 | reconstructed | SEP | 962 | 868 | 0 | 0.0000 | 962 | 0 | -0.5052 |
| ieee24 | reconstructed | absPQ | 962 | 868 | 0 | 0.0000 | 962 | 0 | -0.5052 |
| ieee24 | reconstructed | absQ | 962 | 868 | 0 | 0.0000 | 962 | 0 | -0.5052 |
| ieee24 | reconstructed | gnnexplainer | 962 | 868 | 254 | 0.2640 | 962 | 0 | -0.2415 |
| ieee24 | reconstructed | gradcam | 962 | 868 | 51 | 0.0530 | 962 | 0 | -0.4519 |
| ieee24 | reconstructed | gsat | 580 | 547 | 14 | 0.0241 | 962 | 382 | -0.4810 |
| ieee24 | reconstructed | pgexplainer | 962 | 868 | 0 | 0.0000 | 962 | 0 | -0.5052 |
| ieee24 | reconstructed | random | 962 | 868 | 486 | 0.5052 | 962 | 0 | 0 |
| ieee24 | reconstructed | subgraphx | 194 | 194 | 13 | 0.0670 | 962 | 768 | -0.4072 |
| ieee39 | outage_public | SEP | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | absPQ | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | absQ | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | gnnexplainer | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | gradcam | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | gsat | 276 | 133 | 0 | 0.0000 | 464 | 188 | -0.0181 |
| ieee39 | outage_public | pgexplainer | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0235 |
| ieee39 | outage_public | random | 464 | 137 | 11 | 0.0237 | 464 | 0 | 0 |
| ieee39 | outage_public | subgraphx | 92 | 92 | 0 | 0.0000 | 464 | 372 | -0.0217 |
| ieee39 | public | SEP | 520 | 154 | 13 | 0.0250 | 520 | 0 | -0.0519 |
| ieee39 | public | absPQ | 520 | 154 | 0 | 0.0000 | 520 | 0 | -0.0769 |
| ieee39 | public | absQ | 520 | 154 | 0 | 0.0000 | 520 | 0 | -0.0769 |
| ieee39 | public | gnnexplainer | 520 | 154 | 5 | 0.0096 | 520 | 0 | -0.0673 |
| ieee39 | public | gradcam | 520 | 154 | 14 | 0.0269 | 520 | 0 | -0.0500 |
| ieee39 | public | gsat | 312 | 149 | 0 | 0.0000 | 520 | 208 | -0.0673 |
| ieee39 | public | pgexplainer | 520 | 154 | 0 | 0.0000 | 520 | 0 | -0.0769 |
| ieee39 | public | random | 520 | 154 | 40 | 0.0769 | 520 | 0 | 0 |
| ieee39 | public | subgraphx | 104 | 104 | 0 | 0.0000 | 520 | 416 | -0.0865 |
| ieee39 | reconstructed | SEP | 464 | 137 | 5 | 0.0108 | 464 | 0 | -0.0216 |
| ieee39 | reconstructed | absPQ | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0320 |
| ieee39 | reconstructed | absQ | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0320 |
| ieee39 | reconstructed | gnnexplainer | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0320 |
| ieee39 | reconstructed | gradcam | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0320 |
| ieee39 | reconstructed | gsat | 276 | 133 | 0 | 0.0000 | 464 | 188 | -0.0252 |
| ieee39 | reconstructed | pgexplainer | 464 | 137 | 0 | 0.0000 | 464 | 0 | -0.0320 |
| ieee39 | reconstructed | random | 464 | 137 | 15 | 0.0323 | 464 | 0 | 0 |
| ieee39 | reconstructed | subgraphx | 92 | 92 | 0 | 0.0000 | 464 | 372 | -0.0109 |
| uk | outage_public | SEP | 1000 | 842 | 183 | 0.1830 | 1000 | 0 | -0.8090 |
| uk | outage_public | absPQ | 1000 | 842 | 993 | 0.9930 | 1000 | 0 | 0.0010 |
| uk | outage_public | absQ | 1000 | 842 | 998 | 0.9980 | 1000 | 0 | 0.0060 |
| uk | outage_public | gnnexplainer | 1000 | 842 | 976 | 0.9760 | 1000 | 0 | -0.0160 |
| uk | outage_public | gradcam | 1000 | 842 | 607 | 0.6070 | 1000 | 0 | -0.3850 |
| uk | outage_public | gsat | 200 | 200 | 90 | 0.4500 | 1000 | 800 | -0.5400 |
| uk | outage_public | pgexplainer | 1000 | 842 | 132 | 0.1320 | 1000 | 0 | -0.8600 |
| uk | outage_public | random | 1000 | 842 | 992 | 0.9920 | 1000 | 0 | 0 |
| uk | outage_public | subgraphx | 50 | 50 | 50 | 1.0000 | 1000 | 950 | 0 |
| uk | public | SEP | 1000 | 842 | 640 | 0.6400 | 1000 | 0 | -0.3600 |
| uk | public | absPQ | 1000 | 842 | 1000 | 1.0000 | 1000 | 0 | 0 |
| uk | public | absQ | 1000 | 842 | 1000 | 1.0000 | 1000 | 0 | 0 |
| uk | public | gnnexplainer | 1000 | 842 | 995 | 0.9950 | 1000 | 0 | -0.0050 |
| uk | public | gradcam | 1000 | 842 | 820 | 0.8200 | 1000 | 0 | -0.1800 |
| uk | public | gsat | 200 | 200 | 111 | 0.5550 | 1000 | 800 | -0.4450 |
| uk | public | pgexplainer | 1000 | 842 | 583 | 0.5830 | 1000 | 0 | -0.4170 |
| uk | public | random | 1000 | 842 | 1000 | 1.0000 | 1000 | 0 | 0 |
| uk | public | subgraphx | 50 | 50 | 50 | 1.0000 | 1000 | 950 | 0 |
| uk | reconstructed | SEP | 1000 | 842 | 153 | 0.1530 | 1000 | 0 | -0.8450 |
| uk | reconstructed | absPQ | 1000 | 842 | 998 | 0.9980 | 1000 | 0 | 0.0000 |
| uk | reconstructed | absQ | 1000 | 842 | 998 | 0.9980 | 1000 | 0 | 0.0000 |
| uk | reconstructed | gnnexplainer | 1000 | 842 | 997 | 0.9970 | 1000 | 0 | -0.0010 |
| uk | reconstructed | gradcam | 1000 | 842 | 612 | 0.6120 | 1000 | 0 | -0.3860 |
| uk | reconstructed | gsat | 200 | 200 | 119 | 0.5950 | 1000 | 800 | -0.4050 |
| uk | reconstructed | pgexplainer | 1000 | 842 | 142 | 0.1420 | 1000 | 0 | -0.8560 |
| uk | reconstructed | random | 1000 | 842 | 998 | 0.9980 | 1000 | 0 | 0 |
| uk | reconstructed | subgraphx | 50 | 50 | 50 | 1.0000 | 1000 | 950 | 0 |

## Budget comparisons

| system | protocol | method | budget | n | actual_k_mean | pass_n | PFR | island_n |
|---|---|---|---|---|---|---|---|---|
| ieee24 | outage_public | SEP | fixed5 | 1000 | 5 | 0 | 0.0000 | 686 |
| ieee24 | outage_public | SEP | truth_size | 1000 | 1.2070 | 0 | 0.0000 | 202 |
| ieee24 | outage_public | random | fixed5 | 1000 | 5 | 379 | 0.3790 | 385 |
| ieee24 | outage_public | random | truth_size | 1000 | 1.2070 | 844 | 0.8440 | 101 |
| ieee24 | outage_public | truth | truth_mask | 1000 | 1.2070 | 0 | 0.0000 | 307 |
| ieee24 | outage_public | truth | truth_size | 1000 | 1.2070 | 0 | 0.0000 | 307 |
| ieee24 | public | SEP | fixed5 | 1000 | 5 | 2 | 0.0020 | 488 |
| ieee24 | public | SEP | truth_size | 1000 | 1.2070 | 2 | 0.0020 | 7 |
| ieee24 | public | random | fixed5 | 1000 | 5 | 545 | 0.5450 | 252 |
| ieee24 | public | random | truth_size | 1000 | 1.2070 | 934 | 0.9340 | 45 |
| ieee24 | public | truth | truth_mask | 1000 | 1.2070 | 56 | 0.0560 | 0 |
| ieee24 | public | truth | truth_size | 1000 | 1.2070 | 56 | 0.0560 | 0 |
| ieee24 | reconstructed | SEP | fixed5 | 1000 | 5 | 0 | 0.0000 | 686 |
| ieee24 | reconstructed | random | fixed5 | 1000 | 5 | 486 | 0.4860 | 385 |
| ieee24 | reconstructed | truth | truth_mask | 1000 | 1.2070 | 0 | 0.0000 | 307 |
| ieee39 | outage_public | SEP | fixed5 | 520 | 5 | 0 | 0.0000 | 515 |
| ieee39 | outage_public | SEP | truth_size | 520 | 1.5519 | 287 | 0.5519 | 224 |
| ieee39 | outage_public | random | fixed5 | 520 | 5 | 11 | 0.0212 | 504 |
| ieee39 | outage_public | random | truth_size | 520 | 1.5519 | 260 | 0.5000 | 254 |
| ieee39 | outage_public | truth | truth_mask | 520 | 1.5519 | 10 | 0.0192 | 510 |
| ieee39 | outage_public | truth | truth_size | 520 | 1.5519 | 10 | 0.0192 | 510 |
| ieee39 | public | SEP | fixed5 | 520 | 5 | 13 | 0.0250 | 493 |
| ieee39 | public | SEP | truth_size | 520 | 1.5519 | 484 | 0.9308 | 33 |
| ieee39 | public | random | fixed5 | 520 | 5 | 40 | 0.0769 | 474 |
| ieee39 | public | random | truth_size | 520 | 1.5519 | 326 | 0.6269 | 194 |
| ieee39 | public | truth | truth_mask | 520 | 1.5519 | 460 | 0.8846 | 7 |
| ieee39 | public | truth | truth_size | 520 | 1.5519 | 460 | 0.8846 | 7 |
| ieee39 | reconstructed | SEP | fixed5 | 520 | 5 | 5 | 0.0096 | 515 |
| ieee39 | reconstructed | random | fixed5 | 520 | 5 | 15 | 0.0288 | 504 |
| ieee39 | reconstructed | truth | truth_mask | 520 | 1.5519 | 10 | 0.0192 | 510 |
| uk | outage_public | SEP | fixed5 | 1000 | 5 | 183 | 0.1830 | 815 |
| uk | outage_public | SEP | truth_size | 1000 | 3.4270 | 387 | 0.3870 | 611 |
| uk | outage_public | random | fixed5 | 1000 | 5 | 992 | 0.9920 | 2 |
| uk | outage_public | random | truth_size | 1000 | 3.4270 | 995 | 0.9950 | 1 |
| uk | outage_public | truth | truth_mask | 1000 | 3.4270 | 0 | 0.0000 | 937 |
| uk | outage_public | truth | truth_size | 1000 | 3.4270 | 0 | 0.0000 | 937 |
| uk | public | SEP | fixed5 | 1000 | 5 | 640 | 0.6400 | 318 |
| uk | public | SEP | truth_size | 1000 | 3.4270 | 774 | 0.7740 | 226 |
| uk | public | random | fixed5 | 1000 | 5 | 1000 | 1.0000 | 0 |
| uk | public | random | truth_size | 1000 | 3.4270 | 1000 | 1.0000 | 0 |
| uk | public | truth | truth_mask | 1000 | 3.4270 | 774 | 0.7740 | 226 |
| uk | public | truth | truth_size | 1000 | 3.4270 | 774 | 0.7740 | 226 |
| uk | reconstructed | SEP | fixed5 | 1000 | 5 | 153 | 0.1530 | 815 |
| uk | reconstructed | random | fixed5 | 1000 | 5 | 998 | 0.9980 | 2 |
| uk | reconstructed | truth | truth_mask | 1000 | 3.4270 | 63 | 0.0630 | 937 |

## Fixed-five truth completion

Completion minimum/maximum are ranges over the predeclared repeated completions, not confidence intervals.

| system | protocol | subset | n_evaluations | unique_graph_n | sample_macro_mean_PFR | pooled_completion_pass_n | pooled_completion_record_n | pooled_completion_PFR | mean_completion_level_overall_PFR | balanced_completion_panel | completion_PFR_min | completion_PFR_max | seed_PFR_min | seed_PFR_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ieee24 | outage_public | all | 1000 | 901 | 0 | 0 | 30000 | 0.0000 | 0.0000 | True | 0.0000 | 0.0000 | 0 | 0 |
| ieee24 | outage_public | base_pass | 943 | 850 | 0 | 0 | 28290 | 0.0000 | 0.0000 | True | 0.0000 | 0.0000 | 0 | 0 |
| ieee24 | public | all | 1000 | 901 | 0.0391 | 1173 | 30000 | 0.0391 | 0.0391 | True | 0.0290 | 0.0460 | 0.0310 | 0.0510 |
| ieee24 | public | base_pass | 1000 | 901 | 0.0391 | 1173 | 30000 | 0.0391 | 0.0391 | True | 0.0290 | 0.0460 | 0.0310 | 0.0510 |
| ieee39 | outage_public | all | 520 | 154 | 0.0004 | 7 | 15600 | 0.0004 | 0.0004 | True | 0.0000 | 0.0019 | 0 | 0.0010 |
| ieee39 | outage_public | base_pass | 464 | 137 | 0.0005 | 7 | 13920 | 0.0005 | 0.0005 | True | 0.0000 | 0.0022 | 0 | 0.0011 |
| ieee39 | public | all | 520 | 154 | 0.1146 | 1788 | 15600 | 0.1146 | 0.1146 | True | 0.0865 | 0.1327 | 0.1006 | 0.1244 |
| ieee39 | public | base_pass | 520 | 154 | 0.1146 | 1788 | 15600 | 0.1146 | 0.1146 | True | 0.0865 | 0.1327 | 0.1006 | 0.1244 |
| uk | outage_public | all | 1000 | 842 | 0 | 0 | 30000 | 0.0000 | 0.0000 | True | 0.0000 | 0.0000 | 0 | 0 |
| uk | outage_public | base_pass | 1000 | 842 | 0 | 0 | 30000 | 0.0000 | 0.0000 | True | 0.0000 | 0.0000 | 0 | 0 |
| uk | public | all | 1000 | 842 | 0.7680 | 23041 | 30000 | 0.7680 | 0.7680 | True | 0.7640 | 0.7720 | 0.7297 | 0.8045 |
| uk | public | base_pass | 1000 | 842 | 0.7680 | 23041 | 30000 | 0.7680 | 0.7680 | True | 0.7640 | 0.7720 | 0.7297 | 0.8045 |

## Public-case iteration sensitivity

| system | method | budget | max_iteration | n | converged_n | legacy_pass_n | pass_n | legacy_non_converged_n | island_n | non_converged_n | voltage_n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ieee24 | SEP | fixed5 | 10 | 1000 | 774 | 2 | 2 | 226 | 488 | 196 | 314 |
| ieee24 | SEP | fixed5 | 100 | 1000 | 774 | 2 | 2 | 226 | 488 | 196 | 314 |
| ieee24 | SEP | fixed5 | 50 | 1000 | 774 | 2 | 2 | 226 | 488 | 196 | 314 |
| ieee24 | absPQ | fixed5 | 10 | 1000 | 923 | 0 | 0 | 77 | 964 | 33 | 3 |
| ieee24 | absPQ | fixed5 | 100 | 1000 | 923 | 0 | 0 | 77 | 964 | 33 | 3 |
| ieee24 | absPQ | fixed5 | 50 | 1000 | 923 | 0 | 0 | 77 | 964 | 33 | 3 |
| ieee24 | absQ | fixed5 | 10 | 1000 | 612 | 2 | 2 | 388 | 0 | 388 | 610 |
| ieee24 | absQ | fixed5 | 100 | 1000 | 612 | 2 | 2 | 388 | 0 | 388 | 610 |
| ieee24 | absQ | fixed5 | 50 | 1000 | 612 | 2 | 2 | 388 | 0 | 388 | 610 |
| ieee24 | gnnexplainer | fixed5 | 10 | 1000 | 876 | 294 | 294 | 124 | 552 | 64 | 90 |
| ieee24 | gnnexplainer | fixed5 | 100 | 1000 | 876 | 294 | 294 | 124 | 552 | 64 | 90 |
| ieee24 | gnnexplainer | fixed5 | 50 | 1000 | 876 | 294 | 294 | 124 | 552 | 64 | 90 |
| ieee24 | gradcam | fixed5 | 10 | 1000 | 786 | 94 | 94 | 214 | 850 | 24 | 32 |
| ieee24 | gradcam | fixed5 | 100 | 1000 | 786 | 94 | 94 | 214 | 850 | 24 | 32 |
| ieee24 | gradcam | fixed5 | 50 | 1000 | 786 | 94 | 94 | 214 | 850 | 24 | 32 |
| ieee24 | gsat | fixed5 | 10 | 600 | 556 | 49 | 49 | 44 | 508 | 12 | 31 |
| ieee24 | gsat | fixed5 | 100 | 600 | 556 | 49 | 49 | 44 | 508 | 12 | 31 |
| ieee24 | gsat | fixed5 | 50 | 600 | 556 | 49 | 49 | 44 | 508 | 12 | 31 |
| ieee24 | pgexplainer | fixed5 | 10 | 1000 | 952 | 6 | 6 | 48 | 994 | 0 | 0 |
| ieee24 | pgexplainer | fixed5 | 100 | 1000 | 952 | 6 | 6 | 48 | 994 | 0 | 0 |
| ieee24 | pgexplainer | fixed5 | 50 | 1000 | 952 | 6 | 6 | 48 | 994 | 0 | 0 |
| ieee24 | random | fixed5 | 10 | 1000 | 879 | 545 | 545 | 121 | 252 | 76 | 127 |
| ieee24 | random | fixed5 | 100 | 1000 | 879 | 545 | 545 | 121 | 252 | 76 | 127 |
| ieee24 | random | fixed5 | 50 | 1000 | 879 | 545 | 545 | 121 | 252 | 76 | 127 |
| ieee24 | subgraphx | fixed5 | 10 | 200 | 200 | 13 | 13 | 0 | 187 | 0 | 0 |
| ieee24 | subgraphx | fixed5 | 100 | 200 | 200 | 13 | 13 | 0 | 187 | 0 | 0 |
| ieee24 | subgraphx | fixed5 | 50 | 200 | 200 | 13 | 13 | 0 | 187 | 0 | 0 |
| ieee24 | truth | truth_mask | 10 | 1000 | 957 | 56 | 56 | 43 | 0 | 43 | 901 |
| ieee24 | truth | truth_mask | 100 | 1000 | 957 | 56 | 56 | 43 | 0 | 43 | 901 |
| ieee24 | truth | truth_mask | 50 | 1000 | 957 | 56 | 56 | 43 | 0 | 43 | 901 |
| ieee39 | SEP | fixed5 | 10 | 520 | 505 | 13 | 13 | 15 | 493 | 0 | 14 |
| ieee39 | SEP | fixed5 | 100 | 520 | 505 | 13 | 13 | 15 | 493 | 0 | 14 |
| ieee39 | SEP | fixed5 | 50 | 520 | 505 | 13 | 13 | 15 | 493 | 0 | 14 |
| ieee39 | absPQ | fixed5 | 10 | 520 | 387 | 0 | 0 | 133 | 520 | 0 | 0 |
| ieee39 | absPQ | fixed5 | 100 | 520 | 387 | 0 | 0 | 133 | 520 | 0 | 0 |
| ieee39 | absPQ | fixed5 | 50 | 520 | 387 | 0 | 0 | 133 | 520 | 0 | 0 |
| ieee39 | absQ | fixed5 | 10 | 520 | 456 | 0 | 0 | 64 | 520 | 0 | 0 |
| ieee39 | absQ | fixed5 | 100 | 520 | 456 | 0 | 0 | 64 | 520 | 0 | 0 |
| ieee39 | absQ | fixed5 | 50 | 520 | 456 | 0 | 0 | 64 | 520 | 0 | 0 |
| ieee39 | gnnexplainer | fixed5 | 10 | 520 | 476 | 5 | 5 | 44 | 514 | 1 | 0 |
| ieee39 | gnnexplainer | fixed5 | 100 | 520 | 476 | 5 | 5 | 44 | 514 | 1 | 0 |
| ieee39 | gnnexplainer | fixed5 | 50 | 520 | 476 | 5 | 5 | 44 | 514 | 1 | 0 |
| ieee39 | gradcam | fixed5 | 10 | 520 | 511 | 14 | 14 | 9 | 501 | 0 | 5 |
| ieee39 | gradcam | fixed5 | 100 | 520 | 511 | 14 | 14 | 9 | 501 | 0 | 5 |
| ieee39 | gradcam | fixed5 | 50 | 520 | 511 | 14 | 14 | 9 | 501 | 0 | 5 |
| ieee39 | gsat | fixed5 | 10 | 312 | 305 | 0 | 0 | 7 | 312 | 0 | 0 |
| ieee39 | gsat | fixed5 | 100 | 312 | 305 | 0 | 0 | 7 | 312 | 0 | 0 |
| ieee39 | gsat | fixed5 | 50 | 312 | 305 | 0 | 0 | 7 | 312 | 0 | 0 |
| ieee39 | pgexplainer | fixed5 | 10 | 520 | 136 | 0 | 0 | 384 | 520 | 0 | 0 |
| ieee39 | pgexplainer | fixed5 | 100 | 520 | 136 | 0 | 0 | 384 | 520 | 0 | 0 |
| ieee39 | pgexplainer | fixed5 | 50 | 520 | 136 | 0 | 0 | 384 | 520 | 0 | 0 |
| ieee39 | random | fixed5 | 10 | 520 | 458 | 40 | 40 | 62 | 474 | 4 | 2 |
| ieee39 | random | fixed5 | 100 | 520 | 458 | 40 | 40 | 62 | 474 | 4 | 2 |
| ieee39 | random | fixed5 | 50 | 520 | 458 | 40 | 40 | 62 | 474 | 4 | 2 |
| ieee39 | subgraphx | fixed5 | 10 | 104 | 96 | 0 | 0 | 8 | 103 | 0 | 1 |
| ieee39 | subgraphx | fixed5 | 100 | 104 | 96 | 0 | 0 | 8 | 103 | 0 | 1 |
| ieee39 | subgraphx | fixed5 | 50 | 104 | 96 | 0 | 0 | 8 | 103 | 0 | 1 |
| ieee39 | truth | truth_mask | 10 | 520 | 464 | 460 | 460 | 56 | 7 | 53 | 0 |
| ieee39 | truth | truth_mask | 100 | 520 | 464 | 460 | 460 | 56 | 7 | 53 | 0 |
| ieee39 | truth | truth_mask | 50 | 520 | 464 | 460 | 460 | 56 | 7 | 53 | 0 |
| uk | SEP | fixed5 | 10 | 1000 | 958 | 640 | 640 | 42 | 318 | 42 | 0 |
| uk | SEP | fixed5 | 100 | 1000 | 958 | 640 | 640 | 42 | 318 | 42 | 0 |
| uk | SEP | fixed5 | 50 | 1000 | 958 | 640 | 640 | 42 | 318 | 42 | 0 |
| uk | absPQ | fixed5 | 10 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | absPQ | fixed5 | 100 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | absPQ | fixed5 | 50 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | absQ | fixed5 | 10 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | absQ | fixed5 | 100 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | absQ | fixed5 | 50 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | gnnexplainer | fixed5 | 10 | 1000 | 998 | 995 | 995 | 2 | 0 | 2 | 3 |
| uk | gnnexplainer | fixed5 | 100 | 1000 | 998 | 995 | 995 | 2 | 0 | 2 | 3 |
| uk | gnnexplainer | fixed5 | 50 | 1000 | 998 | 995 | 995 | 2 | 0 | 2 | 3 |
| uk | gradcam | fixed5 | 10 | 1000 | 958 | 820 | 820 | 42 | 138 | 42 | 0 |
| uk | gradcam | fixed5 | 100 | 1000 | 958 | 820 | 820 | 42 | 138 | 42 | 0 |
| uk | gradcam | fixed5 | 50 | 1000 | 958 | 820 | 820 | 42 | 138 | 42 | 0 |
| uk | gsat | fixed5 | 10 | 200 | 160 | 111 | 111 | 40 | 49 | 40 | 0 |
| uk | gsat | fixed5 | 100 | 200 | 160 | 111 | 111 | 40 | 49 | 40 | 0 |
| uk | gsat | fixed5 | 50 | 200 | 160 | 111 | 111 | 40 | 49 | 40 | 0 |
| uk | pgexplainer | fixed5 | 10 | 1000 | 1000 | 583 | 583 | 0 | 417 | 0 | 0 |
| uk | pgexplainer | fixed5 | 100 | 1000 | 1000 | 583 | 583 | 0 | 417 | 0 | 0 |
| uk | pgexplainer | fixed5 | 50 | 1000 | 1000 | 583 | 583 | 0 | 417 | 0 | 0 |
| uk | random | fixed5 | 10 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | random | fixed5 | 100 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | random | fixed5 | 50 | 1000 | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 |
| uk | subgraphx | fixed5 | 10 | 50 | 50 | 50 | 50 | 0 | 0 | 0 | 0 |
| uk | subgraphx | fixed5 | 100 | 50 | 50 | 50 | 50 | 0 | 0 | 0 | 0 |
| uk | subgraphx | fixed5 | 50 | 50 | 50 | 50 | 50 | 0 | 0 | 0 | 0 |
| uk | truth | truth_mask | 10 | 1000 | 1000 | 774 | 774 | 0 | 226 | 0 | 0 |
| uk | truth | truth_mask | 100 | 1000 | 1000 | 774 | 774 | 0 | 226 | 0 | 0 |
| uk | truth | truth_mask | 50 | 1000 | 1000 | 774 | 774 | 0 | 226 | 0 | 0 |

## Release-gate findings

```json
{
  "status": "PASS",
  "errors": {},
  "warnings": {},
  "examples": {}
}
```
