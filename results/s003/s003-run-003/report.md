# Relatório S003

## Comparações primárias

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + | superior |
|---|---|---|---|---|---|---|
| P1 txgcl−gcpal @0.01 | test_f1 | -0.0148 | [-0.0523, +0.0226] | 1.0000 | 2/5 | não |
| P2 txgcl−random_forest @0.01 | test_f1 | -0.3042 | [-0.3799, -0.2285] | 0.0018 | 0/5 | não |
| P3 ΔH(x110)−ΔH(x182) @0.01 | test_f1 | -0.0261 | [-0.2772, +0.2251] | 1.0000 | 2/5 | não |
| P1 txgcl−gcpal @0.05 | test_f1 | +0.0042 | [-0.0541, +0.0625] | 1.0000 | 3/5 | não |
| P2 txgcl−random_forest @0.05 | test_f1 | -0.3190 | [-0.3899, -0.2482] | 0.0014 | 0/5 | não |
| P3 ΔH(x110)−ΔH(x182) @0.05 | test_f1 | +0.0386 | [-0.0589, +0.1362] | 1.0000 | 3/5 | não |
| P1 txgcl−gcpal @0.01 | test_mcc | -0.0091 | [-0.0455, +0.0272] | 1.0000 | 2/5 | não |
| P2 txgcl−random_forest @0.01 | test_mcc | -0.3272 | [-0.3922, -0.2623] | 0.0009 | 0/5 | não |
| P3 ΔH(x110)−ΔH(x182) @0.01 | test_mcc | -0.0527 | [-0.2960, +0.1907] | 1.0000 | 1/5 | não |
| P1 txgcl−gcpal @0.05 | test_mcc | +0.0048 | [-0.0510, +0.0606] | 1.0000 | 3/5 | não |
| P2 txgcl−random_forest @0.05 | test_mcc | -0.3425 | [-0.4298, -0.2553] | 0.0020 | 0/5 | não |
| P3 ΔH(x110)−ΔH(x182) @0.05 | test_mcc | +0.0235 | [-0.0734, +0.1203] | 1.0000 | 3/5 | não |

## Secundária: H1_baselines

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| txgcl−mlp_x @0.01 | test_f1 | +0.0453 | [-0.0319, +0.1226] | 0.5361 | 3/5 |
| txgcl−xgboost @0.01 | test_f1 | -0.1530 | [-0.2725, -0.0334] | 0.1662 | 1/5 |
| txgcl−gcn @0.01 | test_f1 | +0.1707 | [+0.0559, +0.2856] | 0.1308 | 5/5 |
| txgcl−graphsage @0.01 | test_f1 | +0.1009 | [-0.0143, +0.2162] | 0.2874 | 4/5 |
| txgcl−gin @0.01 | test_f1 | +0.1822 | [+0.0577, +0.3067] | 0.1308 | 5/5 |
| txgcl−inspection_l_dgi @0.01 | test_f1 | -0.3335 | [-0.3853, -0.2817] | 0.0006 | 0/5 |
| txgcl−mlp_x @0.05 | test_f1 | -0.0103 | [-0.0776, +0.0570] | 1.0000 | 3/5 |
| txgcl−xgboost @0.05 | test_f1 | -0.3016 | [-0.3588, -0.2445] | 0.0013 | 0/5 |
| txgcl−gcn @0.05 | test_f1 | +0.1070 | [+0.0028, +0.2112] | 0.2320 | 4/5 |
| txgcl−graphsage @0.05 | test_f1 | +0.0175 | [-0.0837, +0.1187] | 1.0000 | 3/5 |
| txgcl−gin @0.05 | test_f1 | +0.0819 | [+0.0133, +0.1505] | 0.1773 | 4/5 |
| txgcl−inspection_l_dgi @0.05 | test_f1 | -0.3396 | [-0.3800, -0.2992] | 0.0002 | 0/5 |
| txgcl−mlp_x @0.01 | test_mcc | +0.0496 | [-0.0276, +0.1268] | 0.4473 | 3/5 |
| txgcl−xgboost @0.01 | test_mcc | -0.1541 | [-0.2752, -0.0330] | 0.1449 | 1/5 |
| txgcl−gcn @0.01 | test_mcc | +0.1946 | [+0.0930, +0.2962] | 0.0481 | 5/5 |
| txgcl−graphsage @0.01 | test_mcc | +0.1158 | [+0.0212, +0.2105] | 0.1449 | 5/5 |
| txgcl−gin @0.01 | test_mcc | +0.2023 | [+0.1071, +0.2976] | 0.0372 | 5/5 |
| txgcl−inspection_l_dgi @0.01 | test_mcc | -0.3562 | [-0.4003, -0.3120] | 0.0003 | 0/5 |
| txgcl−mlp_x @0.05 | test_mcc | -0.0118 | [-0.0800, +0.0564] | 1.0000 | 3/5 |
| txgcl−xgboost @0.05 | test_mcc | -0.3179 | [-0.3830, -0.2529] | 0.0017 | 0/5 |
| txgcl−gcn @0.05 | test_mcc | +0.1055 | [+0.0221, +0.1889] | 0.1449 | 4/5 |
| txgcl−graphsage @0.05 | test_mcc | +0.0216 | [-0.0772, +0.1204] | 1.0000 | 3/5 |
| txgcl−gin @0.05 | test_mcc | +0.0801 | [+0.0228, +0.1373] | 0.1247 | 5/5 |
| txgcl−inspection_l_dgi @0.05 | test_mcc | -0.3752 | [-0.4211, -0.3294] | 0.0003 | 0/5 |

## Secundária: H3_masking

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| txgcl−random_individual | test_f1 | +0.0049 | [-0.0535, +0.0633] | 0.8270 | 2/5 |
| txgcl−random_groups | test_f1 | -0.0208 | [-0.0771, +0.0356] | 0.7279 | 1/5 |
| txgcl−random_individual | test_mcc | +0.0055 | [-0.0518, +0.0628] | 0.8025 | 2/5 |
| txgcl−random_groups | test_mcc | -0.0205 | [-0.0789, +0.0379] | 0.7688 | 1/5 |

## Secundária: components

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| txgcl−no_knn | test_f1 | +0.0185 | [-0.0600, +0.0970] | 1.0000 | 3/5 |
| txgcl−no_edge_dropout | test_f1 | +0.0030 | [-0.0117, +0.0178] | 1.0000 | 2/5 |
| txgcl−no_knn | test_mcc | +0.0271 | [-0.0430, +0.0972] | 0.5499 | 4/5 |
| txgcl−no_edge_dropout | test_mcc | +0.0059 | [-0.0071, +0.0190] | 0.5499 | 3/5 |

## Secundária: reverse_edges

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| reverse−txgcl | test_f1 | +0.0040 | [-0.0441, +0.0520] | 0.8292 | 3/5 |
| reverse−txgcl | test_mcc | -0.0007 | [-0.0490, +0.0476] | 0.9700 | 2/5 |

## Secundária: representation

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| h_only−mlp_x | test_f1 | +0.0919 | [+0.0370, +0.1468] | 0.0193 | 5/5 |
| txgcl−h_only | test_f1 | -0.0466 | [-0.1273, +0.0342] | 0.1845 | 1/5 |
| h_only−mlp_x | test_mcc | +0.0860 | [+0.0373, +0.1347] | 0.0160 | 5/5 |
| txgcl−h_only | test_mcc | -0.0364 | [-0.1066, +0.0338] | 0.2235 | 1/5 |

## Secundária: H4_adaptation

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| s003_txgcl adapt−static @0.01 | test_f1 | +0.0054 | [-0.0109, +0.0218] | 1.0000 | 4/5 |
| s003_txgcl adapt−static @0.05 | test_f1 | +0.0153 | [-0.0381, +0.0688] | 1.0000 | 4/5 |
| gcpal adapt−static @0.01 | test_f1 | -0.0039 | [-0.0332, +0.0253] | 1.0000 | 3/5 |
| gcpal adapt−static @0.05 | test_f1 | +0.0108 | [-0.0332, +0.0548] | 1.0000 | 4/5 |
| s003_txgcl adapt−static @0.01 | post_f1 | -0.0028 | [-0.0092, +0.0036] | 0.8707 | 1/5 |
| s003_txgcl adapt−static @0.05 | post_f1 | -0.0027 | [-0.0156, +0.0101] | 1.0000 | 2/5 |
| gcpal adapt−static @0.01 | post_f1 | -0.0018 | [-0.0161, +0.0125] | 1.0000 | 1/5 |
| gcpal adapt−static @0.05 | post_f1 | -0.0059 | [-0.0142, +0.0025] | 0.4947 | 1/5 |
| s003_txgcl adapt−static @0.01 | pre_f1 | +0.0072 | [-0.0067, +0.0211] | 0.8883 | 4/5 |
| s003_txgcl adapt−static @0.05 | pre_f1 | +0.0192 | [-0.0344, +0.0728] | 0.8883 | 3/5 |
| gcpal adapt−static @0.01 | pre_f1 | -0.0012 | [-0.0369, +0.0346] | 0.9319 | 4/5 |
| gcpal adapt−static @0.05 | pre_f1 | +0.0161 | [-0.0199, +0.0521] | 0.8883 | 3/5 |

## Secundária: H5_robustness

| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |
|---|---|---|---|---|---|
| txgcl−mlp_x dust_1 x110 @0.01 | delta_recall | -0.0076 | [-0.0137, -0.0014] | 0.3740 | 0/5 |
| txgcl−mlp_x dust_2 x110 @0.01 | delta_recall | -0.0168 | [-0.0298, -0.0038] | 0.3474 | 0/5 |
| txgcl−mlp_x dust_3 x110 @0.01 | delta_recall | -0.0238 | [-0.0403, -0.0074] | 0.2702 | 0/5 |
| txgcl−mlp_x dust_1 x110 @0.05 | delta_recall | -0.0153 | [-0.0295, -0.0011] | 0.5228 | 1/5 |
| txgcl−mlp_x dust_2 x110 @0.05 | delta_recall | -0.0316 | [-0.0529, -0.0103] | 0.2645 | 0/5 |
| txgcl−mlp_x dust_3 x110 @0.05 | delta_recall | -0.0447 | [-0.0770, -0.0124] | 0.2956 | 0/5 |
| txgcl−mlp_x dust_1 x182 @0.01 | delta_recall | +0.0009 | [-0.0007, +0.0025] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_2 x182 @0.01 | delta_recall | +0.0004 | [-0.0020, +0.0027] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_3 x182 @0.01 | delta_recall | -0.0000 | [-0.0023, +0.0023] | 1.0000 | 2/5 |
| txgcl−mlp_x noise_0.1 x182 @0.01 | delta_recall | -0.0009 | [-0.0063, +0.0045] | 1.0000 | 2/5 |
| txgcl−mlp_x noise_0.5 x182 @0.01 | delta_recall | +0.0054 | [-0.0136, +0.0244] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_1 x182 @0.01 | delta_recall | -0.0233 | [-0.0548, +0.0083] | 1.0000 | 1/5 |
| txgcl−mlp_x dust_1 x182 @0.05 | delta_recall | +0.0020 | [-0.0091, +0.0132] | 1.0000 | 3/5 |
| txgcl−mlp_x dust_2 x182 @0.05 | delta_recall | +0.0046 | [-0.0202, +0.0294] | 1.0000 | 3/5 |
| txgcl−mlp_x dust_3 x182 @0.05 | delta_recall | +0.0081 | [-0.0315, +0.0478] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_0.1 x182 @0.05 | delta_recall | -0.0039 | [-0.0093, +0.0016] | 1.0000 | 1/5 |
| txgcl−mlp_x noise_0.5 x182 @0.05 | delta_recall | +0.0220 | [-0.0129, +0.0568] | 1.0000 | 5/5 |
| txgcl−mlp_x noise_1 x182 @0.05 | delta_recall | -0.0103 | [-0.0567, +0.0361] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_1 x110 @0.01 | delta_f1 | -0.0039 | [-0.0072, -0.0007] | 0.4116 | 0/5 |
| txgcl−mlp_x dust_2 x110 @0.01 | delta_f1 | -0.0087 | [-0.0156, -0.0019] | 0.4066 | 0/5 |
| txgcl−mlp_x dust_3 x110 @0.01 | delta_f1 | -0.0124 | [-0.0210, -0.0037] | 0.2969 | 0/5 |
| txgcl−mlp_x dust_1 x110 @0.05 | delta_f1 | -0.0100 | [-0.0202, +0.0003] | 0.7036 | 1/5 |
| txgcl−mlp_x dust_2 x110 @0.05 | delta_f1 | -0.0204 | [-0.0366, -0.0041] | 0.4102 | 0/5 |
| txgcl−mlp_x dust_3 x110 @0.05 | delta_f1 | -0.0292 | [-0.0533, -0.0051] | 0.4116 | 1/5 |
| txgcl−mlp_x dust_1 x182 @0.01 | delta_f1 | +0.0005 | [-0.0008, +0.0018] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_2 x182 @0.01 | delta_f1 | +0.0003 | [-0.0020, +0.0025] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_3 x182 @0.01 | delta_f1 | +0.0001 | [-0.0019, +0.0020] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_0.1 x182 @0.01 | delta_f1 | -0.0005 | [-0.0029, +0.0018] | 1.0000 | 2/5 |
| txgcl−mlp_x noise_0.5 x182 @0.01 | delta_f1 | +0.0030 | [-0.0122, +0.0182] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_1 x182 @0.01 | delta_f1 | -0.0125 | [-0.0393, +0.0143] | 1.0000 | 2/5 |
| txgcl−mlp_x dust_1 x182 @0.05 | delta_f1 | +0.0008 | [-0.0075, +0.0092] | 1.0000 | 3/5 |
| txgcl−mlp_x dust_2 x182 @0.05 | delta_f1 | +0.0020 | [-0.0163, +0.0203] | 1.0000 | 3/5 |
| txgcl−mlp_x dust_3 x182 @0.05 | delta_f1 | +0.0039 | [-0.0255, +0.0333] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_0.1 x182 @0.05 | delta_f1 | -0.0029 | [-0.0081, +0.0022] | 1.0000 | 1/5 |
| txgcl−mlp_x noise_0.5 x182 @0.05 | delta_f1 | +0.0117 | [-0.0160, +0.0394] | 1.0000 | 3/5 |
| txgcl−mlp_x noise_1 x182 @0.05 | delta_f1 | -0.0096 | [-0.0463, +0.0271] | 1.0000 | 1/5 |

## Resumo por célula (média ± dp em 5 seeds)

| família | método | variante | X | fração | F1 | MCC | F1 35–42 | F1 43–49 |
|---|---|---|---|---|---|---|---|---|
| ablation | s003_txgcl | no_knn | x182 | 0.01 | 0.388 ± 0.050 | 0.357 ± 0.057 | 0.496 | 0.056 |
| ablation | s003_txgcl | random_individual | x182 | 0.01 | 0.402 ± 0.047 | 0.378 ± 0.036 | 0.521 | 0.046 |
| ablation | s003_txgcl | random_groups | x182 | 0.01 | 0.427 ± 0.044 | 0.404 ± 0.036 | 0.553 | 0.044 |
| ablation | s003_txgcl | no_edge_dropout | x182 | 0.01 | 0.404 ± 0.020 | 0.378 ± 0.017 | 0.517 | 0.051 |
| adaptation | gcpal | causal_adapt | x182 | 0.01 | 0.418 ± 0.020 | 0.391 ± 0.013 | 0.538 | 0.041 |
| adaptation | s003_txgcl | causal_adapt | x182 | 0.01 | 0.412 ± 0.021 | 0.390 ± 0.012 | 0.531 | 0.048 |
| adaptation | gcpal | causal_adapt | x182 | 0.05 | 0.447 ± 0.019 | 0.413 ± 0.019 | 0.550 | 0.033 |
| adaptation | s003_txgcl | causal_adapt | x182 | 0.05 | 0.455 ± 0.017 | 0.424 ± 0.016 | 0.551 | 0.030 |
| features | gcpal | base | x110 | 0.01 | 0.403 ± 0.041 | 0.376 ± 0.044 | 0.537 | 0.025 |
| features | inspection_l_dgi | base | x110 | 0.01 | 0.735 ± 0.026 | 0.741 ± 0.023 | 0.824 | 0.010 |
| features | mlp_x | base | x110 | 0.01 | 0.364 ± 0.099 | 0.354 ± 0.087 | 0.474 | 0.027 |
| features | random_forest | base | x110 | 0.01 | 0.704 ± 0.036 | 0.697 ± 0.041 | 0.809 | 0.010 |
| features | s003_txgcl | base | x110 | 0.01 | 0.383 ± 0.101 | 0.351 ± 0.111 | 0.493 | 0.025 |
| features | xgboost | base | x110 | 0.01 | 0.607 ± 0.054 | 0.583 ± 0.053 | 0.734 | 0.020 |
| features | gcpal | base | x110 | 0.05 | 0.460 ± 0.056 | 0.438 ± 0.049 | 0.582 | 0.038 |
| features | inspection_l_dgi | base | x110 | 0.05 | 0.770 ± 0.004 | 0.771 ± 0.008 | 0.863 | 0.008 |
| features | mlp_x | base | x110 | 0.05 | 0.432 ± 0.045 | 0.421 ± 0.040 | 0.556 | 0.024 |
| features | random_forest | base | x110 | 0.05 | 0.742 ± 0.028 | 0.730 ± 0.037 | 0.850 | 0.011 |
| features | s003_txgcl | base | x110 | 0.05 | 0.460 ± 0.075 | 0.432 ± 0.072 | 0.564 | 0.029 |
| features | xgboost | base | x110 | 0.05 | 0.687 ± 0.059 | 0.670 ± 0.068 | 0.813 | 0.021 |
| main | gcn | base | x182 | 0.01 | 0.236 ± 0.079 | 0.189 ± 0.077 | 0.288 | 0.048 |
| main | gcpal | base | x182 | 0.01 | 0.421 ± 0.010 | 0.393 ± 0.017 | 0.539 | 0.043 |
| main | gin | base | x182 | 0.01 | 0.224 ± 0.088 | 0.182 ± 0.073 | 0.270 | 0.051 |
| main | graphsage | base | x182 | 0.01 | 0.306 ± 0.079 | 0.268 ± 0.071 | 0.384 | 0.023 |
| main | inspection_l_dgi | base | x182 | 0.01 | 0.740 ± 0.023 | 0.740 ± 0.023 | 0.828 | 0.008 |
| main | mlp_x | base | x182 | 0.01 | 0.361 ± 0.043 | 0.334 ± 0.047 | 0.475 | 0.037 |
| main | random_forest | base | x182 | 0.01 | 0.711 ± 0.046 | 0.711 ± 0.045 | 0.808 | 0.008 |
| main | s003_txgcl | base | x182 | 0.01 | 0.407 ± 0.020 | 0.384 ± 0.018 | 0.523 | 0.051 |
| main | xgboost | base | x182 | 0.01 | 0.560 ± 0.091 | 0.538 ± 0.087 | 0.704 | 0.014 |
| main | gcn | base | x182 | 0.05 | 0.333 ± 0.087 | 0.302 ± 0.081 | 0.381 | 0.085 |
| main | gcpal | base | x182 | 0.05 | 0.436 ± 0.025 | 0.403 ± 0.024 | 0.534 | 0.039 |
| main | gin | base | x182 | 0.05 | 0.358 ± 0.060 | 0.328 ± 0.063 | 0.410 | 0.084 |
| main | graphsage | base | x182 | 0.05 | 0.423 ± 0.059 | 0.386 ± 0.057 | 0.495 | 0.027 |
| main | inspection_l_dgi | base | x182 | 0.05 | 0.780 ± 0.009 | 0.783 ± 0.011 | 0.868 | 0.011 |
| main | mlp_x | base | x182 | 0.05 | 0.450 ± 0.036 | 0.420 ± 0.034 | 0.558 | 0.027 |
| main | random_forest | base | x182 | 0.05 | 0.759 ± 0.027 | 0.750 ± 0.036 | 0.866 | 0.013 |
| main | s003_txgcl | base | x182 | 0.05 | 0.440 ± 0.040 | 0.408 ± 0.044 | 0.532 | 0.033 |
| main | xgboost | base | x182 | 0.05 | 0.742 ± 0.021 | 0.726 ± 0.025 | 0.860 | 0.024 |
| main | gcn | base | x182 | 0.1 | 0.340 ± 0.082 | 0.302 ± 0.085 | 0.397 | 0.062 |
| main | gcpal | base | x182 | 0.1 | 0.484 ± 0.041 | 0.450 ± 0.044 | 0.577 | 0.032 |
| main | gin | base | x182 | 0.1 | 0.363 ± 0.055 | 0.339 ± 0.055 | 0.420 | 0.058 |
| main | graphsage | base | x182 | 0.1 | 0.446 ± 0.060 | 0.412 ± 0.061 | 0.520 | 0.026 |
| main | inspection_l_dgi | base | x182 | 0.1 | 0.797 ± 0.011 | 0.801 ± 0.010 | 0.884 | 0.015 |
| main | mlp_x | base | x182 | 0.1 | 0.486 ± 0.024 | 0.452 ± 0.028 | 0.582 | 0.019 |
| main | random_forest | base | x182 | 0.1 | 0.769 ± 0.018 | 0.760 ± 0.025 | 0.872 | 0.010 |
| main | s003_txgcl | base | x182 | 0.1 | 0.468 ± 0.038 | 0.433 ± 0.042 | 0.558 | 0.034 |
| main | xgboost | base | x182 | 0.1 | 0.769 ± 0.014 | 0.757 ± 0.018 | 0.876 | 0.013 |
| main | gcn | base | x182 | 1 | 0.496 ± 0.017 | 0.461 ± 0.019 | 0.568 | 0.096 |
| main | gcpal | base | x182 | 1 | 0.576 ± 0.012 | 0.547 ± 0.012 | 0.663 | 0.019 |
| main | gin | base | x182 | 1 | 0.472 ± 0.031 | 0.446 ± 0.037 | 0.564 | 0.029 |
| main | graphsage | base | x182 | 1 | 0.540 ± 0.019 | 0.508 ± 0.021 | 0.628 | 0.016 |
| main | inspection_l_dgi | base | x182 | 1 | 0.828 ± 0.002 | 0.829 ± 0.002 | 0.914 | 0.033 |
| main | mlp_x | base | x182 | 1 | 0.548 ± 0.013 | 0.516 ± 0.014 | 0.636 | 0.012 |
| main | random_forest | base | x182 | 1 | 0.800 ± 0.004 | 0.795 ± 0.004 | 0.897 | 0.028 |
| main | s003_txgcl | base | x182 | 1 | 0.580 ± 0.024 | 0.551 ± 0.025 | 0.668 | 0.016 |
| main | xgboost | base | x182 | 1 | 0.789 ± 0.013 | 0.778 ± 0.015 | 0.893 | 0.030 |
| representation | s003_txgcl | h_only | x182 | 0.01 | 0.453 ± 0.048 | 0.420 ± 0.049 | 0.552 | 0.040 |
| reverse_edges | s003_txgcl | reverse_edges | x182 | 0.01 | 0.411 ± 0.026 | 0.383 ± 0.027 | 0.531 | 0.041 |
