# Can Test-Time Training Learn from Failures Alone?

This repository implements per-problem test-time training from failed rollouts. A fresh LoRA adapter learns from a batch only when every candidate fails verification. The run stops when it finds a verified solution or exhausts its rollout budget.

| Directory | Contents |
| --- | --- |
| `ttt/ttt/` | SMO, gated redistribution, and failure-only baselines |
| `ttt/sampling/` | Frozen-model sampling and math and code graders |
| `ttt/data/` | Benchmark download and prompt formatting |
| `ttt/benchmarks/countdown/` | Countdown case loading and independent arithmetic verifiers |
| `ttt/analysis/` | Entropy, diversity, and rollout analysis |
| `configs/` | Method and sampling settings |
| `tests/` | CPU unit tests and optional CUDA checks |

## Setup

Use Python 3.11. Install the GPU requirements for vLLM sampling and adaptation on Linux with NVIDIA GPUs. For the unit tests, install `requirements.txt` and `pytest`.

```bash
python -m pip install -r requirements-gpu.txt
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"
python -m ttt.data.download_datasets --only math_500
```

On a Slurm cluster, run these commands inside an allocation and place the working checkout and cache on scratch. On an offline compute node, stage the Hugging Face artifacts first or pass a local model path with `--model`.

## Run a small math experiment

Run from the repository root. This example compares up to eight attempts on the first MATH-500 problem using the same model, prompt format, temperature, and token caps.

```bash
model=Qwen/Qwen3-4B-Instruct-2507

python -m ttt.sampling.vllm_rollout \
  --model "$model" --dataset math_500 --run-name math-base \
  --prompt-format qwen_chat --problem-limit 1 --num-rollouts 8 \
  --temperature 0.6 --top-p 0.95 --tensor-parallel-size 1 \
  --max-new-tokens 256 --max-model-len 2048

python -m ttt.sampling.grade --run-root runs/math-base --k-values 1 4 8

python -m ttt.ttt.run_ttt_uc_kl_smo \
  --model "$model" --dataset math_500 --run-name math-selective-smo \
  --config configs/ttt_uc_kl_selective_smo.yaml \
  --prompt-format qwen_chat --problem-limit 1 --k 4 --max-iters 2 \
  --temperature 0.6 --top-p 0.95 --tensor-parallel-size 1 \
  --max-new-tokens 256 --max-model-len 2048 --max-seq-len 2048 \
  --output-root runs
```

Baseline grades are stored in `runs/math-base/grades/`. Adaptation writes its run metadata, rollouts, and per-problem `outcome.json` to `runs/math-selective-smo/`.

## Benchmark runs

Use `ttt.data.download_datasets --only` to stage public datasets such as `olympiad_bench`, `aime_2024`, `hmmt_feb_2025`, or `codeforces`. Use `llama_chat` for Llama-3.2-Instruct model checkpoints. Code grading executes generated Python and should run in an isolated environment.

Build a hard cohort by grading the frozen model at the desired screening budget and selecting problem IDs with zero correct completions and the full number of attempts. Pass the same cohort to sampling with `--problem-ids-file` and to adaptation with `--problem-ids`. Match the prompt format, sampling settings, and total rollout budget across methods. For adaptation, the maximum number of attempts is `loop.k × loop.max_iters`. Set `eval.enabled` to `false` for a training-loop-only budget.

| Method | Module under `ttt.ttt` | Example config under `configs/` |
| --- | --- | --- |
| SMO with base-policy KL | `run_ttt_uc_kl_smo` | `ttt_uc_kl_smo__4k_p95.yaml` |
| Gated SMO | `run_ttt_uc_kl_smo` | `smo_gated_gamma025.yaml` |
| Flattening | `run_ttt_uc_kl_flatten` | `ttt_uc_kl_flatten__4k_p95.yaml` |
| Unlikelihood | `run_ttt_uc_kl` | `ttt_uc_kl__4k_p95.yaml`, with `--kl-weight 0` for UL alone |
| Negative sample reinforcement | `run_ttt_uc_nsr` | `ttt_uc_nsr_original__4k_p95.yaml` |
| Entropy minimization | `run_ttt_uc_entropy_min` | `ttt_uc_entropy_min__4k_p95.yaml` |
| Verdict-only SDPO on math | `run_ttt_uc_sdpo_math` | `ttt_uc_sdpo_math_binary__4k_p95.yaml` |
| Verdict-only SDPO on code | `run_ttt_uc_sdpo` | `ttt_uc_sdpo_binary__4k_p95.yaml` |

Run a module with `--help` for its available overrides. Use a distinct run name when changing the model, objective, cohort, or sampling settings. The release supplies the methods and configuration examples. Exact paper comparisons also require the selected problem IDs and model revisions for each experiment.

### Countdown

Use `--dataset countdown_hard --countdown-cases PATH` with the SMO runner and one of the settings in `configs/countdown/`. Each line of the supplied JSONL file must contain `id`, `nums`, `target`, and the rendered model `prompt`. Optional `prompt_token_ids` preserve a frozen tokenization. Ask the model to end its response with `<answer>expression</answer>` and use each supplied number exactly once. Both verifiers must agree before a rollout can count as a success.

## Tests

```bash
python -m pip install -r requirements.txt pytest
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

Tests that need uncached tokenizers or unavailable CUDA devices are skipped.
