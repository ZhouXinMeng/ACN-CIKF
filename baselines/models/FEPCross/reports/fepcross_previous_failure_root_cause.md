# Previous FEPCross Failure Root Cause

The previous air-quality adapter used `adapter_input_projection = nn.Linear(input_dim, 1)` in `crosscity_transfer_baselines/adapters/fepcross_adapter.py:108`. With the default `input_dim=13`, canonical `[B,N,24,13]` was compressed to a single mixed scalar before the FEPCross frequency core.

The same adapter expanded one model to joint four-pollutant output through `output_dim=4`, `combined.STmodel.fc = nn.Linear(384, horizon * output_dim)`, and reshaped the flat output to `[B,N,24,4]`. This made PM2.5, PM10, O3, and NO2 share one core and one adapted head.

Therefore, the low-accuracy adaptation likely confounded two changes at once: scalar bottleneck from 13 variables and joint four-pollutant output. The new Phase 1 path removes both by using official-style single-variable, single-target models.
