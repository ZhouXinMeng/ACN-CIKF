# FEPCross Official Architecture Audit

- Official source used for the new adaptation: `FEPCross/_official/FEPCross`.
- Core task identified from code: traffic-style spatiotemporal forecasting using FEPCross frequency-domain pretraining and a combined GWN predictor.
- Official core is effectively univariate: the model consumes a scalar time series plus internally generated position information, while amplitude and phase are derived by FFT along the temporal dimension.
- The official combined predictor default output is 12 steps (`ST_model.fc = Linear(384, 12)`). For the project contract, the wrapper parameterizes this final prediction head to 24 steps while preserving the frequency encoder, aggregate embedding, momentum graph, GWN predictor, losses, and transfer path.
- Different node counts are supported by constructing per-city combined contexts; dry-run used source shape `[2,5,24,1]` and Beijing shape `[2,35,24,1]`.
- A distance adjacency is still required. Source and target do not need node one-to-one identity in this wrapper.
- Compatibility shims are limited to runtime compatibility on Windows and tensor layout: no FEPCross formula is replaced.

Conclusion: univariate adaptation is feasible under the current canonical 24-to-24 protocol.
