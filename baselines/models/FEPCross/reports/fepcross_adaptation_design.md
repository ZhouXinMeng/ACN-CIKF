# FEPCross-Univariate Adaptation Design

The new implementation lives entirely under `FEPCross/`. It does not import MTPB formal code or MTPB outputs.

Design contract:

- four independent pollutant models: PM2.5, PM10, O3, NO2;
- input `[B,N,24,1]`, target `[B,N,24,1]`, prediction `[B,N,24,1]`;
- pollutant indices are resolved by name from `canonical_mainmodel_feature_schema.json`;
- source cities use city-balanced single-city batches; different node counts are never concatenated;
- Beijing test is only constructed for the 2161-window loader check;
- safe checkpoint I/O is implemented independently in `FEPCross/adapted/checkpoint_io.py`.

Phase 1 executed only CPU `dry_run` and `smoke`. Full 1+1, 5+5, and 50+50 training remain disabled for this stage.
