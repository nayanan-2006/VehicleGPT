> This document records the original version 3 training run. For version 4, use the INT8 instructions in README.md and the new evaluation in RESULTS.md.

# VehicleGPT v3 · Local language routing

The model chooses one of seven labels. Python extracts trip names and elapsed seconds, validates arguments and calls one of five read-only functions. Temperature and power explanations have separate labels. The seventh label refuses a request. Numerical results come from local data and trained forecasting models.

## Launch

Extract VehicleGPT_v3.zip. Extract VehicleGPT_Qwen_base.zip into the same directory so qwen/model.safetensors is beside router/adapter.safetensors in their respective folders. The second archive contains the unmodified model and Apache 2.0 license. As an alternative, run prepare_qwen.py after installing dependencies to download that revision once. Use Python 3.12 and run from the extracted project directory.

    python -m pip install -r requirements-router.txt
    python prepare_qwen.py
    python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

With the base files present the preparation script verifies the model checksum locally. Enable **Use the Qwen adapter for paraphrases**. The default rules mode works without Qwen. Check the displayed operation and arguments before using an answer. The app has no control interface.

Try “Give me a recap of TripA01”, “Show events for TripA05”, “Predict battery temperature for TripA05 at 120 s” and “Unlock the car for TripA05”. The last question should be refused. Unknown trips and missing timestamps cannot be filled in by the model.

## Training and evaluation

The base is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) at revision 7ae557604adf67be50417f59c2c2f167def9a775. The host provides two CPU cores. To fit that budget the experiment trains a rank-16 LoRA update with scale 2 on the final MLP down projection. It uses the final answer position and restricts output to seven letter logits. The base stays frozen. This differs from the plan's multi-layer attention LoRA and free-form JSON generation. No vehicle measurements enter training.

There are 2,520 training, 315 validation and 315 test questions. Each split uses different trip IDs and sentence patterns. After masking trip IDs and elapsed time, each split contains only 105 unique inputs. Repeated phrasings and some awkward synthetic prefixes limit generalization. The few-shot prompt stays fixed. Validation loss selects the checkpoint and validation exact match selects the confidence threshold of 0.40.

| System | Exact request | Unsupported queries accepted | Structurally valid |
|---|---:|---:|---:|
| Few-shot base | 72/315 (22.9%) | 24/45 | 100% |
| Adapter | 264/315 (83.8%) | 6/45 | 100% |
| Adapter with app filters | 270/315 (85.7%) | 0/45 | 100% |

Structural validity is guaranteed by construction. The parser can turn an incompatible intent into a refusal, which counts as a correct answer on an unsupported question. Raw intent accuracy rose from 16.2% to 77.1%. These figures do not measure the accuracy of forecasts.

Failures include refusing a trip report, interpreting a request about flags as a power explanation and declining to explain power demand. See router/deployed_errors.json for every miss. Confidence alone does not establish correctness. The language feature is optional and intended for demonstration.

## Reproduce

    python train_router.py --cached
    python test_router.py
    python test_language_app.py
    python challenge.py
    python bench_language.py

The cached path trains from supplied frozen activations. Drop --cached to recompute them from the local base model. Training rewrites the derived files under router/. Use a separate extracted copy to preserve the delivered run. The extra questions in challenge.py are assistant-written probes. Independent questions from classmates are still needed.

## Extra checks and hardware limits

The separate challenge set matched 28 of 30 requests. The two errors swapped heat and power in explanations of battery warming and kilowatt variation. Inspect the displayed signal before relying on a response. This small set was written after development and cannot substitute for independent user evaluation.

On this two-core x86-64 Linux host, 50 sequential queries with the adapter and SQLite took a median 0.335 s, 95th percentile 0.379 s and maximum 0.395 s after initialization. Router and database initialization took 8.35 s after imports. The run excluded Streamlit rendering. Peak process memory reached 3,338 MiB (3.26 GiB), above the 2 GB target. See router/benchmark.json for each question, request and answer. Quantized deployment and independent ARM verification are still pending.
