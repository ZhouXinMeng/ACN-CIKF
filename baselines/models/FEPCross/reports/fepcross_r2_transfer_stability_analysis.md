# FEPCross R2 Transfer Stability Analysis

PM2.5 remains a weak/persistent negative transfer case after 5+5. The negative gap is small at best checkpoint (`MAE -0.0161`, `R2 -0.0062`) but every aligned target epoch remains negative, so the R1 negative-transfer signal was not merely a one-epoch fluctuation.

O3 becomes a stable positive-transfer case. Transfer beats Scratch on both MAE and R2 in all five aligned target epochs, and best checkpoint gain is positive for both metrics.

This supports continuing FEPCross only conditionally: O3 has a clear reason to proceed, while PM2.5 needs to be flagged as pollutant-sensitive rather than assumed generally transferable.

Beijing test metrics were not computed.
