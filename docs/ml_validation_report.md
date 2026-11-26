# Phase 4 - training and validation report (generated)

Turnaround 60 min | alert horizon day 7 | seed 42

Metrics are patient-weighted; confusion counts are snapshots. Calibration and thresholds
were fitted on this validation set, so these numbers are optimistic. Brackets are 95%
intervals from resampling patients.

## Cross-validation on training patients (model selection)
| target | model | cv_roc_auc | cv_pr_auc | cv_brier |
|---|---|---|---|---|
| kidney | prevalence | 0.4849 | 0.0531 | 0.05216 |
| kidney | logistic | 0.8467 | 0.4052 | 0.04104 |
| kidney | random_forest | 0.8839 | 0.5368 | 0.03594 |
| kidney | lightgbm | 0.9075 | 0.5998 | 0.03348 |
| blood | prevalence | 0.4847 | 0.0654 | 0.06338 |
| blood | logistic | 0.8979 | 0.4916 | 0.04711 |
| blood | random_forest | 0.9339 | 0.5728 | 0.04205 |
| blood | lightgbm | 0.9429 | 0.6047 | 0.04169 |
| coagulation | prevalence | 0.4819 | 0.0529 | 0.05216 |
| coagulation | logistic | 0.8402 | 0.3776 | 0.04362 |
| coagulation | random_forest | 0.9164 | 0.5011 | 0.03741 |
| coagulation | lightgbm | 0.9251 | 0.4733 | 0.03929 |
| electrolytes | prevalence | 0.4841 | 0.0744 | 0.07103 |
| electrolytes | logistic | 0.7318 | 0.1845 | 0.07431 |
| electrolytes | random_forest | 0.8116 | 0.2654 | 0.06295 |
| electrolytes | lightgbm | 0.7962 | 0.236 | 0.0663 |
| liver | prevalence | 0.4885 | 0.0515 | 0.05029 |
| liver | logistic | 0.9057 | 0.4957 | 0.03487 |
| liver | random_forest | 0.9303 | 0.6262 | 0.03148 |
| liver | lightgbm | 0.9351 | 0.6042 | 0.03209 |
| glucose | prevalence | 0.4827 | 0.0614 | 0.0598 |
| glucose | logistic | 0.8619 | 0.3558 | 0.05167 |
| glucose | random_forest | 0.8747 | 0.3611 | 0.04871 |
| glucose | lightgbm | 0.8822 | 0.375 | 0.05138 |
| death_or_icu_long | prevalence | 0.4842 | 0.0138 | 0.01416 |
| death_or_icu_long | logistic | 0.7886 | 0.2479 | 0.01257 |
| death_or_icu_long | random_forest | 0.7921 | 0.3542 | 0.01122 |
| death_or_icu_long | lightgbm | 0.795 | 0.3285 | 0.01175 |
| death | prevalence | 0.4773 | 0.0058 | 0.00604 |
| death | logistic | 0.5201 | 0.0084 | 0.00713 |
| death | random_forest | 0.5256 | 0.019 | 0.0061 |
| death | lightgbm | 0.5085 | 0.0107 | 0.00607 |
| long_stay | prevalence | 0.4942 | 0.0905 | 0.08321 |
| long_stay | logistic | 0.8528 | 0.408 | 0.07001 |
| long_stay | random_forest | 0.8863 | 0.469 | 0.06161 |
| long_stay | lightgbm | 0.8876 | 0.4565 | 0.06319 |

## Validation
| target | role | model | pos_rows | prevalence | roc_auc | pr_auc | sensitivity | specificity | precision | balanced_accuracy | macro_f1 | brier | tn/fp/fn/tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kidney | selected | lightgbm | 187 | 0.047 | 0.922 [0.88-0.96] | 0.580 [0.43-0.71] | 0.874 [0.75-0.97] | 0.815 [0.79-0.84] | 0.190 | 0.845 | 0.604 | 0.029 | 5459/1200/27/160 |
| kidney | baseline | logistic | 187 | 0.047 | 0.868 [0.79-0.93] | 0.545 [0.39-0.69] | 0.811 [0.69-0.91] | 0.787 [0.76-0.81] | 0.159 | 0.799 | 0.571 | 0.030 | 5331/1328/59/128 |
| blood | selected | lightgbm | 382 | 0.060 | 0.903 [0.86-0.93] | 0.372 [0.25-0.51] | 0.922 [0.84-0.98] | 0.766 [0.74-0.79] | 0.200 | 0.844 | 0.597 | 0.046 | 5101/1786/32/350 |
| blood | baseline | logistic | 382 | 0.060 | 0.855 [0.79-0.90] | 0.293 [0.19-0.41] | 0.885 [0.79-0.96] | 0.696 [0.66-0.73] | 0.156 | 0.790 | 0.541 | 0.049 | 4650/2237/47/335 |
| coagulation | selected | random_forest | 212 | 0.048 | 0.945 [0.91-0.97] | 0.522 [0.32-0.70] | 0.954 [0.88-1.00] | 0.814 [0.79-0.84] | 0.204 | 0.884 | 0.617 | 0.031 | 5306/1412/19/193 |
| coagulation | baseline | logistic | 212 | 0.048 | 0.879 [0.82-0.93] | 0.385 [0.22-0.54] | 0.803 [0.67-0.91] | 0.816 [0.79-0.84] | 0.179 | 0.809 | 0.593 | 0.036 | 5366/1352/63/149 |
| electrolytes | selected | random_forest | 378 | 0.068 | 0.802 [0.74-0.86] | 0.279 [0.18-0.40] | 0.648 [0.53-0.76] | 0.823 [0.80-0.85] | 0.209 | 0.735 | 0.603 | 0.056 | 5404/1249/130/248 |
| electrolytes | baseline | logistic | 378 | 0.068 | 0.768 [0.69-0.83] | 0.224 [0.14-0.33] | 0.646 [0.53-0.76] | 0.793 [0.77-0.82] | 0.184 | 0.719 | 0.579 | 0.059 | 5227/1426/134/244 |
| liver | selected | random_forest | 177 | 0.058 | 0.954 [0.92-0.97] | 0.649 [0.47-0.78] | 0.874 [0.75-0.97] | 0.912 [0.89-0.93] | 0.380 | 0.893 | 0.740 | 0.032 | 4171/488/39/138 |
| liver | baseline | logistic | 177 | 0.058 | 0.929 [0.86-0.97] | 0.544 [0.38-0.70] | 0.879 [0.76-0.97] | 0.892 [0.87-0.91] | 0.336 | 0.886 | 0.713 | 0.036 | 4071/588/35/142 |
| glucose | selected | lightgbm | 117 | 0.050 | 0.906 [0.85-0.95] | 0.355 [0.19-0.56] | 0.955 [0.86-1.00] | 0.761 [0.72-0.80] | 0.174 | 0.858 | 0.579 | 0.039 | 2710/930/7/110 |
| glucose | baseline | logistic | 117 | 0.050 | 0.887 [0.80-0.95] | 0.354 [0.19-0.56] | 0.838 [0.68-0.99] | 0.850 [0.82-0.88] | 0.227 | 0.844 | 0.636 | 0.040 | 3107/533/28/89 |
| death_or_icu_long | selected | random_forest | 219 | 0.015 | 0.838 [0.73-0.93] | 0.250 [0.09-0.47] | 0.652 [0.43-0.87] | 0.951 [0.94-0.96] | 0.166 | 0.802 | 0.618 | 0.012 | 11082/758/55/164 |
| death_or_icu_long | baseline | logistic | 219 | 0.015 | 0.731 [0.58-0.87] | 0.103 [0.03-0.24] | 0.602 [0.38-0.82] | 0.813 [0.79-0.83] | 0.045 | 0.707 | 0.489 | 0.014 | 9299/2541/66/153 |
| death | selected | random_forest | 111 | 0.008 | 0.758 [0.56-0.93] | 0.037 [0.01-0.10] | 0.684 [0.33-1.00] | 0.833 [0.81-0.85] | 0.032 | 0.759 | 0.484 | 0.008 | 9745/2203/18/93 |
| death | baseline | logistic | 111 | 0.008 | 0.706 [0.44-0.91] | 0.190 [0.01-0.42] | 0.684 [0.37-0.98] | 0.749 [0.73-0.77] | 0.021 | 0.717 | 0.448 | 0.007 | 8828/3120/29/82 |
| long_stay | selected | random_forest | 1392 | 0.083 | 0.900 [0.87-0.92] | 0.456 [0.36-0.57] | 0.822 [0.75-0.89] | 0.834 [0.81-0.85] | 0.309 | 0.828 | 0.675 | 0.056 | 8473/2194/239/1153 |
| long_stay | baseline | logistic | 1392 | 0.083 | 0.891 [0.86-0.92] | 0.472 [0.37-0.58] | 0.872 [0.81-0.93] | 0.756 [0.73-0.78] | 0.244 | 0.814 | 0.618 | 0.056 | 7474/3193/196/1196 |


## Remaining length of stay
| model | cv_mae | cv_rmse |
|---|---|---|
| median | 4.109 | 9.866 |
| ridge | 3.958 | 8.969 |
| random_forest | 3.202 | 8.112 |
| lightgbm | 2.721 | 8.493 |

| role | model | rows | mae | rmse |
|---|---|---|---|---|
| selected | lightgbm | 11948 | 2.830720229093055 | 9.315430753313507 |
| baseline | median | 11948 | 4.235608597584564 | 10.510031656663859 |
