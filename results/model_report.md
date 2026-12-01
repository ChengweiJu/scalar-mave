# Core model report

Primary outcome `n_patients_enz`: 104 patient-variant observations across 17 distinct SNVs, of 1940 AR LBD SNVs modelled.

## Model comparison (discovery cohort)
| model         | terms                           |   loglik |      aic |      bic |   pearson_dispersion |   patients_at_risk |   cv_loglik |   cv_loglik_per_variant |   n_variants |   n_observed |   n_patients |   max_predicted_count |   total_predicted |      auc |   recall_at_10 |   recall_at_25 |   recall_at_50 |   spearman_observed |     cv_auc |   cv_spearman_observed |
|:--------------|:--------------------------------|---------:|---------:|---------:|---------------------:|-------------------:|------------:|------------------------:|-------------:|-------------:|-------------:|----------------------:|------------------:|---------:|---------------:|---------------:|---------------:|--------------------:|-----------:|-----------------------:|
| intercept     | -                               | -623.141 | 1248.28  | 1253.85  |             0.617736 |                452 |    -663.806 |               -0.342168 |         1940 |           17 |          104 |             0.0536082 |               104 | 0.5      |      0.0588235 |      0.0588235 |      0.0588235 |          nan        | nan        |             nan        |
| mutation_only | q_log_mu                        | -601.49  | 1206.98  | 1218.12  |             0.59571  |                452 |    -644.881 |               -0.332413 |         1940 |           17 |          104 |             0.290251  |               104 | 0.676272 |      0.0588235 |      0.117647  |      0.117647  |           -0.152568 |   0.627344 |              -0.377142 |
| invitro_only  | q_function,q_enz_resid          | -265.714 |  537.427 |  554.139 |             0.249321 |                452 |    -354.933 |               -0.182955 |         1940 |           17 |          104 |            15.207     |               104 | 0.879325 |      0.235294  |      0.411765  |      0.647059  |            0.667934 |   0.875929 |               0.674284 |
| joint         | q_log_mu,q_function,q_enz_resid | -254.682 |  517.364 |  539.645 |             0.238053 |                452 |    -338.912 |               -0.174697 |         1940 |           17 |          104 |            17.5544    |               104 | 0.88997  |      0.294118  |      0.470588  |      0.647059  |            0.678093 |   0.887584 |               0.645077 |

| model         | coefficients                                                                                                                      |
|:--------------|:----------------------------------------------------------------------------------------------------------------------------------|
| intercept     | intercept only                                                                                                                    |
| mutation_only | q_log_mu=+0.653 [+0.275,+1.031] p=0.00071                                                                                         |
| invitro_only  | q_function=+1.175 [+0.469,+1.882] p=0.0011; q_enz_resid=+3.086 [+1.619,+4.553] p=3.7e-05                                          |
| joint         | q_log_mu=+0.446 [+0.081,+0.811] p=0.017; q_function=+1.098 [+0.339,+1.858] p=0.0046; q_enz_resid=+2.945 [+1.500,+4.391] p=6.5e-05 |

## Robust Wald tests against the joint model
| reduced_model   | dropped_terms                   |   df |   wald_chi2 |     p_value |
|:----------------|:--------------------------------|-----:|------------:|------------:|
| intercept       | q_log_mu,q_function,q_enz_resid |    3 |    76.5716  | 1.66808e-16 |
| mutation_only   | q_function,q_enz_resid          |    2 |    16.5095  | 0.000260022 |
| invitro_only    | q_log_mu                        |    1 |     5.74135 | 0.0165701   |

## Mutation supply on its natural scale
|   beta_ln_mu |    ci_lo |   ci_hi |   standard_error |   p_vs_zero |   z_vs_one |   p_vs_one |   multiplicative_null |
|-------------:|---------:|--------:|-----------------:|------------:|-----------:|-----------:|----------------------:|
|     0.571885 | 0.140656 | 1.00311 |         0.220019 |   0.0093427 |   -1.94581 |  0.0516774 |                     1 |

## Held-out trial (Alliance A031201)
| model         |   heldout_n_aa_changes |   heldout_n_observed |   heldout_n_patients |   heldout_auc |   heldout_recall_at_10 |   heldout_recall_at_25 |   heldout_recall_at_50 |   heldout_spearman_observed |
|:--------------|-----------------------:|---------------------:|---------------------:|--------------:|-----------------------:|-----------------------:|-----------------------:|----------------------------:|
| mutation_only |                   1717 |                    4 |                   34 |      0.772548 |                   0    |                   0    |                      0 |                        -0.6 |
| invitro_only  |                   1717 |                    4 |                   34 |      0.994016 |                   0.75 |                   0.75 |                      1 |                        -0.8 |
| joint         |                   1717 |                    4 |                   34 |      0.995914 |                   0.75 |                   0.75 |                      1 |                        -0.8 |

## After deleting the three dominant hotspots
| model         | terms                           |   loglik |     aic |     bic |   pearson_dispersion |   patients_at_risk |   cv_loglik |   cv_loglik_per_variant |   n_variants |   n_observed |   n_patients |   max_predicted_count |   total_predicted |      auc |   recall_at_10 |   recall_at_25 |   recall_at_50 |   spearman_observed |     cv_auc |   cv_spearman_observed |
|:--------------|:--------------------------------|---------:|--------:|--------:|---------------------:|-------------------:|------------:|------------------------:|-------------:|-------------:|-------------:|----------------------:|------------------:|---------:|---------------:|---------------:|---------------:|--------------------:|-----------:|-----------------------:|
| intercept     | -                               | -180.195 | 362.389 | 367.959 |             0.166487 |                452 |    -185.68  |              -0.09581   |         1938 |           15 |           32 |             0.0165119 |                32 | 0.5      |      0.0666667 |      0.0666667 |      0.0666667 |          nan        | nan        |             nan        |
| mutation_only | q_log_mu                        | -169.377 | 342.754 | 353.893 |             0.155397 |                452 |    -180.54  |              -0.0931577 |         1938 |           15 |           32 |             0.133035  |                32 | 0.668816 |      0.0666667 |      0.133333  |      0.133333  |           -0.256452 |   0.615029 |              -0.289875 |
| invitro_only  | q_function,q_enz_resid          | -118.031 | 242.062 | 258.771 |             0.102407 |                452 |    -140.274 |              -0.072381  |         1938 |           15 |           32 |             1.64818   |                32 | 0.859802 |      0.2       |      0.466667  |      0.6       |            0.675749 |   0.827942 |               0.551516 |
| joint         | q_log_mu,q_function,q_enz_resid | -109.059 | 226.118 | 248.396 |             0.093182 |                452 |    -131.034 |              -0.0676129 |         1938 |           15 |           32 |             2.81045   |                32 | 0.882579 |      0.266667  |      0.4       |      0.6       |            0.606103 |   0.847287 |               0.517635 |

| model         | coefficients                                                                                                                     |
|:--------------|:---------------------------------------------------------------------------------------------------------------------------------|
| intercept     | intercept only                                                                                                                   |
| mutation_only | q_log_mu=+0.834 [-0.136,+1.805] p=0.092                                                                                          |
| invitro_only  | q_function=+0.669 [+0.123,+1.214] p=0.016; q_enz_resid=+2.068 [+1.048,+3.087] p=7e-05                                            |
| joint         | q_log_mu=+0.695 [+0.105,+1.286] p=0.021; q_function=+0.592 [+0.135,+1.049] p=0.011; q_enz_resid=+1.986 [+1.020,+2.952] p=5.6e-05 |

## Held-out trial, hotspots deleted from both cohorts
|   heldout_n_aa_changes |   heldout_n_observed |   heldout_n_patients |   heldout_auc |   heldout_recall_at_10 |   heldout_recall_at_25 |   heldout_recall_at_50 | model                   |
|-----------------------:|---------------------:|---------------------:|--------------:|-----------------------:|-----------------------:|-----------------------:|:------------------------|
|                   1715 |                    2 |                    5 |      0.999124 |                      1 |                      1 |                      1 | joint_locked_no_hotspot |
