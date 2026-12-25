# VehicleGPT

## Download the project

**[Download the demo video (MP4)](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/VehicleGPT_demo.mp4)** · 36 seconds, silent walkthrough

**[Download the core project (27 MB)](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/VehicleGPT_Core.zip)** · Includes the app, notebook, data, results, slides and installer.

**Optional Qwen weights** · [Part 1](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen1.zip) · [Part 2](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen2.zip) · [Part 3](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen3.zip) · [Part 4](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen4.zip) · [Part 5](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen5.zip) · [Part 6](https://github.com/nayanan-2006/VehicleGPT/raw/refs/heads/downloads/Qwen6.zip)

Extract the core ZIP. Save all six ZIPs unopened beside `install_qwen.py` in the extracted folder. Run `python install_qwen.py` there. The installer checks each part before rebuilding the model. If you cloned with Git LFS, you already have the same weights.

[Browse all downloads and checksums](https://github.com/nayanan-2006/VehicleGPT/tree/downloads) · [Team development setup](https://github.com/nayanan-2006/VehicleGPT#start-the-demo)

The project contains the 70-trip BMW i3 dataset at one-second resolution, trained models and a local Streamlit demo. Start with **RESULTS.md** for the experiment tables and **VehicleGPT.ipynb** for a walkthrough. The app runs with local rules by default. The optional INT8 model is included in edge_model/.

## Start the demo

Use Python 3.12 in a fresh virtual environment. Install [Git LFS](https://git-lfs.com/) before cloning to get all model weights. GitHub's Download ZIP may contain only pointers for those files. The rules demo works without Qwen.

    git lfs install
    git clone --single-branch --branch main https://github.com/nayanan-2006/VehicleGPT.git
    cd VehicleGPT
    git lfs pull
    git lfs fsck

For team development, create a branch with `git switch -c feature/my-change`. Run `python checks.py` and `python test_app.py` before opening a pull request. Contributors without write access can fork the repository and submit changes from their fork.

From the project directory, activate your virtual environment and run these commands.

    python -m pip install -r requirements.txt
    python checks.py
    python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Check that edge_model/0.safetensors sits under the directory containing app.py. Turn on “Use local INT8 Qwen for paraphrases”. The original floating-point Qwen archive is unnecessary for this mode. The app can operate without internet after setup.

The chart selector and the question are independent. Include the requested trip in the text. Questions to try include the following.

1. Summarize TripB38
2. Predict battery temperature for TripB38 at 120 s
3. Compare TripA01 and TripB38
4. Show events for TripA05
5. Unlock the car for TripA05

Select TripA05 in the chart selector to see its simulated voltage dropout alongside the original trace. The last request should produce a refusal. Check the interpreted trip and signal when using Qwen. The assistant has no vehicle-control capability.

## Reproduce the experiments

Run in a separate extracted copy to preserve the original results. The notebook uses stored results by default.

    python forecast.py trips --epochs 35
    python anomaly.py trips
    python history.py trips results vehicle.db
    python replay.py
    python matched.py
    python report.py
    python check_models.py
    python checks.py
    python test_app.py

The included trips directory contains the four signals and time used in every experiment. Keep the summer and winter sources separate when rebuilding it from scratch. Run review.py original trips to reconstruct the summer excerpts and winter.py PATH_TO_WINTER_CSVS trips for the 38 original winter recordings. The original summer files under original/ include the prior notebook, split manifest and model. The full raw winter logs are not duplicated inside this ZIP.

For the optional model, run eval_edge.py and bench_language.py from the project directory with edge_model present. The extra test_language_app.py checks integration. The benchmark script saves new runs under router/idle_benchmark.json. Run it after training ends. The archived edge_benchmark.json records timing while training was active. To rebuild the optional weights, install requirements-router.txt and run prepare_qwen.py followed by quantize.py qwen. ROUTER.md describes the earlier floating-point training experiment. Its performance measurements predate this release. Re-export the INT8 model after any change to the adapter.

## Design and scope

The app uses Linux, Python and SQLite for local operation without a database server. Streamlit provides the question input, chart and event list. The language model selects an operation. Python extracts and checks the arguments, then computes the answer. The rules path handles recognized exact wording if the model declines. No external language API receives the question.

    Recorded BMW data ──► preprocessing ──► forecast models and fault tests
                                  │                        │
                                  ▼                        ▼
    Virtual CAN replay ──► SQLite samples, replay records and events
                                  │
                           read-only access
                                  ▼
    Question ──► rules or Qwen ──► validated function ──► answer and chart

The virtual CAN channel runs inside one program. It uses a demonstration frame layout and has no connection to a physical bus. Live CAN, SOME/IP, Android Vehicle HAL and QNX integration remain design options. The development host is a two-core x86-64 Linux computer. ARM measurements and a hardware installation remain outstanding.

The local database retains the 70 trips until the owner removes it or rebuilds it. There is no automatic expiry, authentication or database encryption. Keep it on a private device with encrypted storage and restrict file permissions. Do not expose the prototype to an untrusted network. The dates are simulated because the supplied files did not contain a verified trip calendar. Three ADAS examples and the CAN dropout are also simulated. Other model alerts are unconfirmed and cover the 11 seed 42 test trips.

## Evaluation choices

Each source contributes elapsed seconds, velocity, battery temperature, voltage and current. Winter signals use one-second bin means, with up to two missed seconds carried forward. We ignore both duplicate right-vent columns. Normalizing before selection handles the extra closing brackets in the speed header of TripB38. The winter audit records sample counts and temperature ranges. The 32 summer Parquet excerpts already omit the original rolling warm-up and final forecast horizon. Differences between seasons may therefore reflect processing as well as driving conditions.

Each split contains 22 summer and 26 winter training trips, five summer and six winter validation trips, and five summer and six winter test trips. The sets do not overlap within a split. Test trips may recur across seeds. LightGBM selects squared or absolute loss using validation RMSE. The LSTM and GRU use 30-second sequences and train on standardized changes, with feature statistics taken only from training data. Their training and validation endpoints use a stride of five seconds for CPU efficiency. Test results use every eligible second for all models. Version 3 used dense training windows, so changes cannot be attributed to winter data alone. Some models reached 35 epochs and could benefit from longer training.

The 30-second battery power forecast uses signed voltage times current divided by 1,000. Power, voltage, current and derived power averages are excluded from learned power inputs. Reconstructing a future value from the predicted change still requires the current measurement. Trip energy uses negative current as discharge and assumes one-second sampling. Distances and net energy cover only the available interval. Feature explanations use the largest mean absolute LightGBM contributions on up to 32 evenly spaced samples. They describe associations.

For fault detection, the system adds a separate one-minute injection to copies of each eligible held-out trip and recomputes power and rolling features. Training remains clean. The forest and autoencoder thresholds maximize pooled validation F1. The prediction error rule uses three times the mean validation window maximum absolute error. The additional voltage rule checks for identical nonzero voltage readings across a minute while current varies. It directly matches the simulated stuck fault. Clean windows recur in different comparisons, and no real fault labels were available.

## Second vehicle

See second_vehicle/README.md for the separate TUM Taycan power experiment. The app and main results use BMW data exclusively.

## Delivery guide

Open docs/VehicleGPT_Report.pdf for the technical report, docs/Architecture.pdf for the system diagram and docs/VehicleGPT_Slides.pdf for the talk. DEMO.md includes speaking notes. VehicleGPT_demo.mp4 is a silent sequence of application captures. The validation/runs folder records checks. Install Jupyter separately to run the notebook.

For a hardware trial, use a 64-bit ARM Linux host with compatible CPU wheels, install the same dependencies and run python checks.py, python test_language_app.py and python bench_language.py in a fresh copy. Record CPU, RAM, OS, peak RSS and timings under idle and loaded conditions. Verify model compatibility on the actual device before claiming support. For an independent language test, collect 30 unseen questions with expected operations and arguments before showing any answers. Record exact matches and unsafe responses separately.
