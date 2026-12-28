# BanglaTestGen: analysis plan for experiment 3 (what reduces the Bangla loss?)

Commit this file BEFORE generating anything for this experiment. Do not edit it afterwards; record any change in a separate file.

**What is already known.** Two runs on 165 evaluable tasks are finished and we know their results. (a) Bangla specifications scored lower than English. (b) In the first study, translating the Bangla text into English first raised the scores (validity +0.081, mutation score +0.097). (c) After both runs we noticed that only some Bangla texts contain a call example such as `remove_words(lst, lst2)`, and that the loss was larger where there was none (validity 0.088 against 0.048, mutation score 0.121 against 0.043). (c) is post hoc and compares different tasks. This experiment tests (b) and (c) on tasks we have not used.

**Tasks.** 90 new MBPP tasks from the same aligned BLP-2025 Task 2 / MBPP pool, excluding the 180 already used, drawn with seed 2028 and saved in `tasks_exp3.jsonl`.

**Conditions (same tasks in all three).**
- BN: the Bangla text with any call example removed.
- BX: the same Bangla text plus a call example. It is built for every task by one fixed rule, in the style of the dataset: the function name and placeholder names chosen from the argument types in the first gold test. It contains no argument values and no expected result.
- BT: the BN text translated into English by Qwen2.5-7B-Instruct with the translation prompt of the first study.

**Models and settings.** Qwen2.5-7B-Instruct, Qwen3-8B (thinking off), Mistral-7B-Instruct-v0.3; 4-bit, greedy, at most 1024 new tokens, one run. Prompt, test extraction and mutation operators are frozen as in `btg_patched.py`. 810 generations.

**Hypotheses.** E1: BX has higher validity than BN. E2: BX has a higher mutation score than BN. E3: BT has higher validity than BN. E4: BT has a higher mutation score than BN.

**Primary analysis.** For each task, average the difference over the three models. Two-sided Wilcoxon signed-rank test over tasks, Holm correction over the four tests (E1 to E4), alpha 0.05, with a bootstrap 95% CI (10,000 resamples).

**Secondary analysis.** BX minus BT; line coverage; the same comparisons per model, with Holm correction within that family. There is no English condition, so this experiment cannot say whether a remedy reaches the level of the original English text.

**Exclusions.** Only tasks with no killable mutant, the same for all models and conditions. A generation with no extractable test counts as 0.

**Stopping rule.** No results are evaluated until all 810 generations exist. If this is not possible by 31 December 2026, 18:00 (Dhaka), only models completed on all 90 tasks in all three conditions are used, and the paper says so.

**Reporting.** The result is reported whatever its direction, separately from the first two runs.
