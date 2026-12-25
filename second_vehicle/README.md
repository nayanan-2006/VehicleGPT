# Porsche Taycan • exploratory power results

Source and attribution — Nico Rosenberger and Markus Lienkamp (2025), CAN Data of a Porsche Taycan during Real-world Driving Scenarios, Technical University of Munich. https://doi.org/10.14459/2025mp1774217.001 • https://creativecommons.org/licenses/by/4.0/

The analysis snapshot includes 19 SHA-512 verified files from a 92-file manifest. Further requests timed out. See verified.csv for counts of nonmissing readings. No verified recording had temp_battery_avg. Only realdriving_2 and realdriving_92 contained the speed and electrical signals together. No claim is made about the remaining files.

Changes to source data include column selection, plausibility screening, one-second means and forward filling up to two seconds within a trip. Screening ranges in source units are 0–400 for speed, 100–1100 V, ±2000 A and −50 to 100 °C. These are analyst assumptions because a matching min/max dictionary was unavailable. seconds.parquet contains the two processed trips. The target is signed voltage times current divided by 1000 at t+30 seconds. The fixed 100-tree LightGBM predicts change from speed and its trailing ten-second average. The current power anchors the prediction. Each trip serves once as the test set with the other used for training. No validation or tuning was possible. The seed column identifies the fold.

| Average over two held-out trips | MAE (kW) | RMSE (kW) |
|---|---:|---:|
| Persistence | 18.81 | 28.93 |
| Training mean | 26.07 | 31.69 |
| LightGBM | 25.66 | 34.48 |

Persistence performed best on average. LightGBM missed badly on trip 92. The two folds have unequal durations and receive equal weight. BMW data and weights never enter this experiment.

Run python second_vehicle/experiment.py from the project root to reproduce the table offline. For an expanded study in a separate copy, run python second_vehicle/acquire.py RAW_DIRECTORY with curl installed and then python second_vehicle/experiment.py RAW_DIRECTORY. Expanded runs change the sample and switch to three validation-based splits at five eligible trips.
