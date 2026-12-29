# BanglaTestGen

Code, plans and data for the paper **"BanglaTestGen: Does Writing the Specification in Bangla Weaken LLM-Generated Unit Tests?"**

Three open models (Qwen2.5-7B-Instruct, Qwen3-8B, Mistral-7B-Instruct-v0.3) write unit tests for MBPP tasks from English or Bangla specifications. We score validity, mutation score and line coverage.

## Main results

Differences are averaged over the three models. Brackets are bootstrap 95% confidence intervals.

| Run | Tasks | Comparison | Validity | Mutation score |
|---|---|---|---|---|
| First study | 78 | English - Bangla | +0.070 [0.037, 0.105] | +0.089 [0.040, 0.139] |
| Confirmatory run | 87 | English - Bangla | +0.073 [0.032, 0.116] | +0.089 [0.035, 0.145] |
| Remedy experiment | 79 | Bangla + call example - Bangla | +0.047 [0.008, 0.086] | +0.114 [0.056, 0.171] |
| Remedy experiment | 79 | Translated to English - Bangla | +0.002 [-0.043, 0.044] | +0.027 [-0.031, 0.085] |

The pooled analysis of the first study was chosen after its results were known. The other two runs followed plans that were committed before generation.

## Files

| File | Content |
|---|---|
| `btg_patched.py` | Pipeline: task preparation, translation, generation, test extraction, mutation, scoring |
| `PLAN_confirmatory.md` | Plan for the confirmatory run (commit `6689d58`) |
| `PLAN_experiment3.md` | Plan for the remedy experiment (commit `82dd469`) |
| `tasks_bt.jsonl`, `gens.jsonl`, `results_all.csv` | First study: tasks, raw model outputs, scores |
| `tasks_new.jsonl`, `gens_new.jsonl`, `results_new.csv` | Confirmatory run |
| `tasks_exp3_bt.jsonl`, `gens_exp3_all.jsonl`, `results_exp3.csv` | Remedy experiment |
| `taxonomy_labeled.csv`, `taxonomy_second_annotator_done.csv` | Error labels: first labels and second annotator |
| `bt_check_30_done.csv` | Human check of 30 back-translations |

Condition names: `en` English, `bn` Bangla, `bt` Bangla translated into English by Qwen2.5, `bx` Bangla plus a call example.

## Reproduce the scores

Scoring needs no GPU.

```bash
pip install pandas scipy
python btg_patched.py evaluate --tasks tasks_exp3_bt.jsonl --gens gens_exp3_all.jsonl --out results_check.csv
```

Use the matching task and output files for the other two runs. The command runs model-written tests, so use a sandbox such as Colab.

## Generate again

This needs a GPU (we used a free Colab T4) and `transformers`, `accelerate` and `bitsandbytes`.

```bash
python btg_patched.py generate --backend hf --model Qwen/Qwen3-8B --langs bn,bx,bt --tasks tasks_exp3_bt.jsonl --out gens_again.jsonl
```

## Data sources

Task texts come from [MBPP](https://arxiv.org/abs/2108.07732) and from MBPP-Bangla ([TigerCoder](https://arxiv.org/abs/2509.09101)), taken from the BLP-2025 Task 2 files. Please cite those works if you use the tasks.
