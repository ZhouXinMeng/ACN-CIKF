# FEPCross R1 1+1 Summary

R1 completed all four serial experiments: PM2.5 Transfer, PM2.5 Scratch, O3 Transfer, and O3 Scratch. Beijing test metrics were not computed.

Gate: `True` for `ready_for_fepcross_5plus5`; `blocking_p0_issue=False`.

Transfer gain:

```csv
pollutant,transfer_MAE,transfer_R2,scratch_MAE,scratch_R2,MAE_gain,R2_gain,assessment
PM2.5,28.86086082458496,0.12388026714324951,28.564790725708008,0.14436686038970947,-0.2960700988769531,-0.02048659324645996,negative transfer
O3,31.791240692138672,0.4984796643257141,31.802005767822266,0.4964316487312317,0.01076507568359375,0.002048015594482422,preliminary positive transfer
```

Validation metrics:

```csv
model,experiment,pollutant,training_mode,validation_windows,node_count,horizon,prediction_shape,MAE,RMSE,R2,norm_MAE,norm_RMSE,norm_R2,beijing_test_used
FEPCross-Univariate,pm25_transfer,PM2.5,transfer,673,35,24,"[673, 35, 24, 1]",28.86086082458496,39.757381439208984,0.12388026714324951,1.0610084533691406,1.4615962505340576,0.12388014793395996,False
FEPCross-Univariate,pm25_scratch,PM2.5,scratch,673,35,24,"[673, 35, 24, 1]",28.564790725708008,39.28980255126953,0.14436686038970947,1.0501244068145752,1.4444066286087036,0.14436674118041992,False
FEPCross-Univariate,o3_transfer,O3,transfer,673,35,24,"[673, 35, 24, 1]",31.791240692138672,41.57896041870117,0.4984796643257141,0.8469071984291077,1.1076486110687256,0.49847984313964844,False
FEPCross-Univariate,o3_scratch,O3,scratch,673,35,24,"[673, 35, 24, 1]",31.802005767822266,41.66377258300781,0.4964316487312317,0.8471939563751221,1.1099079847335815,0.49643176794052124,False
```

Note: Windows detached/background launch attempts failed due shell/path/runtime handling, so the final successful R1 run was executed synchronously in this Codex turn. It still used the same serial experiment protocol and did not run 5+5 or Beijing test.
