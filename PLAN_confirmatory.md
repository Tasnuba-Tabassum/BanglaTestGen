# BanglaTestGen: analysis plan for the confirmatory run

Commit this file BEFORE generating anything on the new tasks. Do not edit it afterwards; record any change in a separate file.

**What is already known.** The first study (90 MBPP tasks, 78 evaluable, 3 models) is finished and its results are known to us. Pooled over models, Bangla specifications scored lower than English (validity 0.070, mutation score 0.089). That pooled analysis was chosen after seeing the per-model results. This run tests the same claim on tasks we have not used.

**Tasks.** 90 new MBPP tasks from the same aligned BLP-2025 Task 2 / MBPP pool, excluding the first 90, drawn with seed 2027. The drawn IDs are saved in `tasks_new.jsonl`.

**Models and settings.** Qwen2.5-7B-Instruct, Qwen3-8B (thinking off), Mistral-7B-Instruct-v0.3; 4-bit, greedy, at most 1024 new tokens, one run, English and Bangla specifications. Prompt, test extraction and mutation operators are frozen as in `btg_patched.py`.

**Hypotheses.** C1: validity is lower with Bangla. C2: mutation score is lower with Bangla.

**Primary analysis.** For each task, average EN minus BN over the three models. Two-sided Wilcoxon signed-rank test over tasks, Holm correction over the two tests (C1, C2), alpha 0.05, with a bootstrap 95% CI (10,000 resamples).

**Secondary analysis.** Pooled line coverage; the same comparisons per model (Holm over nine).

**Exclusions.** Only tasks with no killable mutant, the same for all models and languages. A generation with no extractable test counts as 0.

**Stopping rule.** No results are evaluated until all 540 generations exist. If the GPU quota prevents this by 29 December 2026, only models completed on all 90 tasks are used, and the paper says so.

**Reporting.** The result is reported whatever its direction. The new tasks are reported separately from the first 78 before any combined estimate is shown.
