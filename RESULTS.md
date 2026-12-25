# VehicleGPT results

The 32 summer excerpts and 38 winter recordings contain 106,657 one-second samples. Each split has 48 training, 11 validation and 11 test trips. Seed 42 retains the original summer groups and adds winter trips. Seeds 1 and 2 reshuffle whole trips. The test sets may overlap across seeds.

## Forecast errors

Values are means ± sample standard deviations. The training mean is an additional constant reference calculated from future training values.

### Battery temperature (°C)

| Model | MAE | RMSE |
|---|---:|---:|
| persistence | 0.08066 ± 0.00838 | 0.30176 ± 0.01540 |
| LightGBM | 0.11265 ± 0.00255 | 0.27057 ± 0.00440 |
| LSTM | 0.10982 ± 0.00950 | 0.26794 ± 0.01435 |
| GRU | 0.11058 ± 0.01130 | 0.27064 ± 0.01686 |
| Training mean | 6.59594 ± 0.40370 | 7.70839 ± 0.33353 |

### Battery power (kW)

| Model | MAE | RMSE |
|---|---:|---:|
| persistence | 11.64435 ± 0.80149 | 18.83955 ± 0.12861 |
| LightGBM | 11.21308 ± 0.31505 | 17.22787 ± 0.16273 |
| LSTM | 10.64733 ± 0.53642 | 16.97896 ± 0.11449 |
| GRU | 10.65562 ± 0.55767 | 16.85888 ± 0.40396 |
| Training mean | 12.16621 ± 3.18777 | 18.16512 ± 3.77479 |

## Simulated fault detection

Eleven positive windows per fault on seed 42. The same clean windows recur in different comparisons. The results cannot estimate real fault prevalence.

| Fault | Detector | Precision | Recall | F1 | ROC AUC |
|---|---|---:|---:|---:|---:|
| temp_spike | error | 0.169 | 1.000 | 0.289 | 0.989 |
| stuck_sensor | error | 0.000 | 0.000 | 0.000 | 0.478 |
| dropout | error | 0.000 | 0.000 | 0.000 | 0.581 |
| current_spike | error | 0.061 | 0.273 | 0.100 | 0.831 |
| temp_spike | forest | 0.011 | 0.091 | 0.020 | 0.680 |
| stuck_sensor | forest | 0.011 | 0.091 | 0.020 | 0.496 |
| dropout | forest | 0.073 | 0.636 | 0.131 | 0.878 |
| current_spike | forest | 0.100 | 0.909 | 0.180 | 0.924 |
| temp_spike | autoencoder | 0.440 | 1.000 | 0.611 | 0.991 |
| stuck_sensor | autoencoder | 0.333 | 0.182 | 0.235 | 0.829 |
| dropout | autoencoder | 0.733 | 1.000 | 0.846 | 1.000 |
| current_spike | autoencoder | 0.647 | 1.000 | 0.786 | 0.998 |
| temp_spike | flatline | 0.000 | 0.000 | 0.000 | 0.500 |
| stuck_sensor | flatline | 1.000 | 1.000 | 1.000 | 1.000 |
| dropout | flatline | 0.000 | 0.000 | 0.000 | 0.500 |
| current_spike | flatline | 0.000 | 0.000 | 0.000 | 0.500 |

## Seasonal error by target

These are means across the three experiments. Samples within each season receive equal weight inside a run. Summer excerpts exclude some early and late observations. Winter recordings use the full available span.

| Target | Season | Model | MAE | RMSE |
|---|---|---|---:|---:|
| Power (kW) | Summer | GRU | 10.7229 | 16.5517 |
| Power (kW) | Summer | LSTM | 10.7371 | 16.6306 |
| Power (kW) | Summer | LightGBM | 11.2747 | 17.1391 |
| Power (kW) | Summer | persistence | 11.9452 | 18.2975 |
| Power (kW) | Winter | GRU | 10.6077 | 16.9274 |
| Power (kW) | Winter | LSTM | 10.6012 | 17.0716 |
| Power (kW) | Winter | LightGBM | 11.1627 | 17.1832 |
| Power (kW) | Winter | persistence | 11.4967 | 19.0339 |
| Temperature (°C) | Summer | GRU | 0.0628 | 0.1702 |
| Temperature (°C) | Summer | LSTM | 0.0601 | 0.1694 |
| Temperature (°C) | Summer | LightGBM | 0.0674 | 0.1803 |
| Temperature (°C) | Summer | persistence | 0.0385 | 0.1821 |
| Temperature (°C) | Winter | GRU | 0.1331 | 0.3018 |
| Temperature (°C) | Winter | LSTM | 0.1332 | 0.2985 |
| Temperature (°C) | Winter | LightGBM | 0.1329 | 0.2956 |
| Temperature (°C) | Winter | persistence | 0.1005 | 0.3391 |

## What the results support

For temperature, persistence has the smallest three-run mean absolute error. The LSTM cuts mean RMSE from 0.302 to 0.268 °C, an 11.2% reduction. On rows where temperature changed, its MAE averaged 0.844 °C versus 1.020 °C for persistence. Choose the metric before deciding which model to use.

For power, the GRU had the lowest mean RMSE at 16.86 kW, down 10.5% from persistence. Its advantage over the LSTM was just 0.12 kW. The LSTM had the lowest mean absolute error. The constant training mean varied much more between splits, so the results do not establish a universal winner.

Winter had larger temperature errors than summer. Among the learned models, summer RMSE was lowest for the LSTM at 0.1694 °C. Winter RMSE was lowest for LightGBM at 0.2956 °C. The two seasons have different source trimming, so these are descriptive comparisons.

On the 5,968 matched summer test endpoints from seed 42, the original LightGBM model had 0.309 °C RMSE and the revised mixed-season model had 0.091 °C. On the 67 rows with an actual change, the original model had the lower MAE, 0.548 versus 0.695 °C. The revised model uses a different target and feature set, so the comparison cannot isolate the effect of adding winter data.

The nonzero voltage rule flagged all 11 stuck simulations without any false positives in this test. This is a direct match to how the synthetic fault was made. The autoencoder caught every simulated temperature spike but had 44% precision for this fault. Unconfirmed alerts should not be interpreted as diagnoses.

## Quantized language routing

The final Qwen model merges the LoRA update and stores linear weights as per-channel INT8. It converts one matrix at a time to floating point using a reusable buffer. An earlier trial that quantized activations also matched only 99 of 315 requests. The delivered implementation keeps activations in floating point. This is a PyTorch CPU implementation. It does not require GGUF or llama.cpp.

The original model with application checks matched 270 of 315 synthetic requests. The final INT8 router matched 273 of 315 (86.7%) and refused all 45 unsupported examples. These are only 105 distinct inputs after masking IDs and timestamps. The additional 30 assistant-written questions yielded 28 correct requests. One question about kilowatts routed to temperature, and one temperature forecast was refused. Classmate-written questions remain untested.

## Local CPU response times

These 50 requests include all five supported operations, five summer trips and five winter trips. Measurements use the local x86-64 Linux host with two CPU cores. Timings include the router and data lookup but exclude startup and rendering. Memory is peak process RSS, excluding the browser. The requested ARM device remains untested.

| Run | Setup (s) | Median (s) | 95th percentile (s) | Maximum (s) | Over 2 s | Peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Training active | 8.78 | 1.55 | 4.17 | 7.16 | 14/50 | 827 |
| After training | 2.93 | 0.45 | 0.83 | 1.17 | 0/50 | 830 |

## Remaining evidence

The two seasons belong to the same BMW i3 dataset. See second_vehicle/README.md for a separate exploratory TUM power experiment. Comparisons between seasons also reflect the trimmed summer inputs. Validate transfer across vehicles and collect real fault labels before deployment. See README.md for the data path, privacy limitations and reproduction instructions.
