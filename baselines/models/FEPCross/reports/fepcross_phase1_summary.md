# FEPCross Phase 1 Summary

Created an isolated `FEPCross` workspace and copied the local official source into `FEPCross/_official/FEPCross` without modifying the original project copy.

Result: `FEPCross-Univariate` is feasible for the controlled single-pollutant path. The new path uses `[B,N,24,1] -> [B,N,24,1]`, builds four independent pollutant models, avoids `Linear(13,1)`, avoids joint four-pollutant output, and keeps Beijing test to loader/window checks only.

Dry-run passed on CPU. Smoke passed on CPU: PM2.5 source single batch changed parameters by `2.990621`, O3 target single batch changed parameters by `1.490597`, checkpoint round-trip diff was `0.0`, and the core transfer path affected predictions with L1 change `0.434271`.

The next generated command files are in `FEPCross/commands/`; they were not executed.
