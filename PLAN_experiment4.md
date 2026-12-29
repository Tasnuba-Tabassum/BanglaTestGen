# BanglaTestGen: analysis plan for experiment 4 (is the call example specific to Bangla?)

Commit this file BEFORE generating anything for this experiment. Do not edit it afterwards; record any change in a separate file.

**What is already known.** Experiment 3 is finished. On 79 evaluable tasks, adding a call example to the Bangla text (BX against BN) raised validity by 0.047 and mutation score by 0.114, averaged over the three models. We know the BN and BX scores of every task. No English condition has been generated for these tasks.

**Tasks.** The same 90 tasks as experiment 3 (`tasks_exp3.jsonl`).

**New conditions.**
- EN: the original English MBPP text.
- EX: the same English text plus the call example that was used for BX in experiment 3, unchanged.

BN and BX are reused from experiment 3 and are not generated again.

**Models and settings.** The same three models, prompt, 4-bit greedy decoding, test extraction and mutation operators as before (`btg_patched.py`, frozen). 540 new generations.

**Questions and primary analysis.** For each task, scores are averaged over the three models. Four two-sided Wilcoxon signed-rank tests over tasks, with Holm correction over the four, alpha 0.05, and bootstrap 95% CIs (10,000 resamples):
- G1, G2: EX minus EN, for validity and mutation score. Does the example also help in English?
- G3, G4: (BX minus BN) minus (EX minus EN), for validity and mutation score. Is the gain larger in Bangla?

If G3 and G4 are not significant, we will say that we could not show a difference between the languages, not that the gain is equal.

**Secondary analysis.** EN minus BN; EN minus BX (does Bangla with an example reach plain English?); EX minus BX; line coverage; the same comparisons per model.

**Exclusions.** Only tasks with no killable mutant, the same as in experiment 3. A generation with no extractable test counts as 0.

**Stopping rule.** No results are evaluated until all 540 generations exist. If this is not possible by 1 January 2027, 18:00 (Dhaka), the experiment is not used in the main results and the paper says that it was started and not finished.

**Reporting.** The result is reported whatever its direction.
