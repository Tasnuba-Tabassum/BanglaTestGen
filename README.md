# BanglaTestGen

Code, plans and data for the paper **"BanglaTestGen: Does Writing the Specification in Bangla Weaken LLM-Generated Unit Tests?"**

Three open models (Qwen2.5-7B-Instruct, Qwen3-8B, Mistral-7B-Instruct-v0.3) write unit tests for MBPP tasks from English or Bangla specifications. We score validity, mutation score and line coverage.

## Main results

Differences are averaged over the three models. Brackets are bootstrap 95% confidence intervals.

| Run | Tasks | Comparison | Validity | Mutation score |
|---|---|---|---|---|
| First study | 78 | English - Bangla | +0.070 [0.037, 0.105] | +0.089 [0.041, 0.140] |
| Confirmatory run | 87 | English - Bangla | +0.073 [0.032, 0.116] | +0.089 [0.035, 0.145] |
| Remedy run 1 | 79 | Bangla + call example - Bangla | +0.047 [0.008, 0.086] | +0.114 [0.056, 0.171] |
| Remedy run 1 | 79 | Translated to English - Bangla | +0.002 [-0.043, 0.044] | +0.027 [-0.031, 0.085] |
| Remedy run 2 | 79 (same) | English + call example - English | +0.083 [0.035, 0.131] | +0.090 [0.036, 0.143] |
| Remedy run 2 | 79 (same) | Gain in Bangla - gain in English | -0.036 [-0.080, 0.008] | +0.025 [-0.031, 0.081] |

The pooled analysis of the first study was chosen after its results were known. The other three runs followed plans that were committed before generation.

## Files

| File | Content |
|---|---|
| `btg_patched.py` | Pipeline: task preparation, translation, generation, test extraction, mutation, scoring |
| `make_remedy_tasks.py` | Draws the task samples, removes or adds the call example (`bn`, `bx`, `ex`) |
| `analyze_paper.py` | All tables and significance tests in the paper, from the score files |
| `check_bundled_tests.py` | Section IV-E: validity gap without tests that call the function more than once |
| `PLAN_confirmatory.md` | Plan for the confirmatory run (commit `6689d58`) |
| `PLAN_experiment3.md` | Plan for remedy run 1 (commit `82dd469`) |
| `PLAN_experiment4.md` | Plan for remedy run 2 (commit `e4305ca`) |
| `tasks_bt.jsonl`, `gens.jsonl`, `results_all.csv` | First study: tasks, raw model outputs, scores |
| `results_first_rule.csv` | First study scored with the earlier test-extraction rule (Qwen2.5 and Mistral) |
| `tasks_new.jsonl`, `gens_new.jsonl`, `results_new.csv` | Confirmatory run |
| `tasks_exp3_bt.jsonl`, `gens_exp3_all.jsonl`, `results_exp3.csv`, `results_exp3_invalid.csv` | Remedy run 1 (`_invalid`: every invalid test with its error) |
| `tasks_exp4.jsonl`, `gens_exp4.jsonl`, `results_exp4.csv`, `results_exp4_invalid.csv` | Remedy run 2: same tasks, English with and without the call example |
| `taxonomy_final.csv` | Error labels reported in the paper (one annotator, 40 invalid tests) |
| `taxonomy_second_annotator_done.csv` | The same labels as the annotator returned them, without model and language. The name is from our first design, where this person was the second annotator; the paper calls this person "one annotator" |
| `taxonomy_labeled.csv` | Labels from the first pass, not used in the paper |
| `taxonomy_unused_sheet.csv` | A second person's sheet, not used for the results (agrees on 6 of 40 tests, kappa 0.01) |
| `bt_check_30_done.csv` | Human check of 30 back-translations |

Condition names: `en` English, `bn` Bangla, `bt` Bangla translated into English by Qwen2.5, `bx` Bangla plus a call example, `ex` English plus the same call example.

## Reproduce the statistics

No GPU and no model output is needed.

```bash
pip install pandas scipy
python make_remedy_tasks.py --check
python analyze_paper.py
```

The two scripts collect code that was first run in notebooks. They were added after the runs; the rules and tests are the ones in the plans.

## Reproduce the scores

Scoring needs no GPU.

```bash
pip install pandas scipy
python btg_patched.py evaluate --tasks tasks_exp3_bt.jsonl --gens gens_exp3_all.jsonl --out results_check.csv
```

Use the matching task and output files for the other runs. The command runs model-written tests, so use a sandbox such as Colab.

## Generate again

This needs a GPU (we used a free Colab T4) and `transformers`, `accelerate` and `bitsandbytes`.

```bash
python btg_patched.py generate --backend hf --model Qwen/Qwen3-8B --langs bn,bx,bt --tasks tasks_exp3_bt.jsonl --out gens_again.jsonl
```

## Versions

The statistics were checked with Python 3.13, pandas 3.0.5, scipy 1.18.1 and numpy 2.5.3. The model runs used the newest `transformers`, `accelerate` and `bitsandbytes` available in Colab on the day of each run (December 2026); we did not record the exact versions.

`btg_patched.py` was committed on 29 December 2026, after the confirmatory run and remedy run 1.

## Data sources

Task texts come from [MBPP](https://arxiv.org/abs/2108.07732) and from MBPP-Bangla ([TigerCoder](https://arxiv.org/abs/2509.09101)), taken from the BLP-2025 Task 2 files. Please cite those works if you use the tasks.
