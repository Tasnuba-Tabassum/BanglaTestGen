"""Statistics in the paper, computed from the committed score files.

    pip install pandas scipy
    python analyze_paper.py

Wrong-argument counts (Section IV-H) also need the *_invalid.csv files that
`btg_patched.py evaluate` writes next to its output; see README.md.
"""
import json, os, re
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, wilcoxon
from btg_patched import boot_ci, cliffs_delta, holm

METRICS = ["validity", "mutation_score", "line_cov"]


def scores(path):
    return pd.read_csv(path).fillna({"line_cov": 0})


def wide(rows, metric):
    return rows.pivot_table(index=["task_id", "model"], columns="lang", values=metric)


def pooled(diff):
    """One value per task: the mean of the three models' differences."""
    return diff.unstack("model").dropna().mean(axis=1).values


def summary(diff):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(42)
    means = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return dict(n=len(d), diff=d.mean(), lo=np.percentile(means, 2.5), hi=np.percentile(means, 97.5), p=wilcoxon(d).pvalue)


def show(title, rows, n_holm=0):
    t = pd.DataFrame(rows)
    if n_holm:
        t.loc[t.index[:n_holm], "p_holm"] = holm(list(t.p[:n_holm]))
    print(f"\n== {title}\n{t.round(4).to_string(index=False)}")


def compare(rows, a, b, metrics=METRICS):
    return [dict(test=f"{a}-{b}", metric=m, **summary(pooled(wide(rows, m)[a] - wide(rows, m)[b]))) for m in metrics]


def per_model(rows, pairs, metrics=METRICS):
    out = []
    for a, b in pairs:
        for model in sorted(rows.model.unique()):
            for m in metrics:
                w = wide(rows, m).xs(model, level="model")
                out.append(dict(model=model.split("/")[-1], test=f"{a}-{b}", metric=m, mean_a=w[a].mean(), mean_b=w[b].mean(), **summary(w[a] - w[b])))
    return out


first, confirm = scores("results_all.csv"), scores("results_new.csv")
exp3, exp4 = scores("results_exp3.csv"), scores("results_exp4.csv")
remedy = pd.concat([exp3, exp4])

# Table I uses the bootstrap and Cliff's delta of the pipeline
table1 = []
for model in sorted(first.model.unique()):
    for m in METRICS:
        w = wide(first, m).xs(model, level="model")
        lo, hi = boot_ci(list(w.en - w.bn))
        table1.append(dict(model=model.split("/")[-1], metric=m, en=w.en.mean(), bn=w.bn.mean(), diff=(w.en - w.bn).mean(), lo=lo, hi=hi,
                           p=wilcoxon(w.en, w.bn).pvalue, cliff=cliffs_delta(list(w.en), list(w.bn))))
show("Table I: first study per model", table1, 9)
show("First study, pooled (exploratory)", compare(first, "en", "bn"), 3)
show("First study, translation (post hoc)", compare(first, "bt", "bn") + compare(first, "bt", "en"))
show("Table II: confirmatory run, primary (Holm over 2) and line coverage", compare(confirm, "en", "bn"), 2)
show("Confirmatory run per model", per_model(confirm, [("en", "bn")]), 9)

both = []
for model in sorted(first.model.unique()):
    v, w = (wide(first, m).xs(model, level="model") for m in ("n_valid", "mutation_score"))
    keep = (v.en > 0) & (v.bn > 0)
    both.append(dict(model=model.split("/")[-1], **summary((w.en - w.bn)[keep])))
show("Section IV-D: mutation gap where both languages have a valid test", both)

both = []
for name, rows in (("first", first), ("confirmatory", confirm), ("third sample", remedy)):
    v, w = wide(rows, "n_valid"), wide(rows, "mutation_score")
    keep = (v.en > 0) & (v.bn > 0)
    both.append(dict(run=name, **summary((w.en - w.bn)[keep].groupby("task_id").mean())))
show("Section IV-D: the same, averaged per task (exploratory)", both)

every = pd.concat([first, confirm, remedy])
every = every[every.lang.isin(["en", "bn"])]
v, w = wide(every, "n_valid"), wide(every, "mutation_score")
keep = (v.en > 0) & (v.bn > 0)
show("Section IV-D: the same, all samples (exploratory)", [summary((w.en - w.bn)[keep].groupby("task_id").mean())])
same = (v.en > 0) & (v.en == v.bn)
print("cases with the same number of valid tests in both languages:", same.sum())
show("Section IV-D: mutation gap in these cases (exploratory)", [summary((w.en - w.bn)[same].groupby("task_id").mean())])
show("Section V: all three samples together (exploratory)", compare(every, "en", "bn"))

# Section IV-G: tasks whose Bangla text spells "tuple" as \u099f\u09bf\u09aa\u09b2
for name, rows, f in (("first", first, "tasks_bt.jsonl"), ("confirmatory", confirm, "tasks_new.jsonl")):
    odd = {t["id"] for t in map(json.loads, open(f, encoding="utf-8")) if "\u099f\u09bf\u09aa\u09b2" in t["bn_spec"]}
    show(f"{name} run without the {len(odd & set(rows.task_id))} evaluable tasks with this spelling", compare(rows[~rows.task_id.isin(odd)], "en", "bn"))

if os.path.exists("results_first_rule.csv"):
    old = scores("results_first_rule.csv")
    print("\n== Section IV-E: earlier extraction rule (Qwen2.5 and Mistral only)")
    print(old.groupby(["model", "lang"])[METRICS].mean().round(3).to_string())
    print("share of generations without a test:", (old.n_parsed == 0).groupby([old.model, old.lang]).mean().round(3).to_dict())

# Section IV-H: tasks with and without a call example in the Bangla text
example = {}
for f in ("tasks_bt.jsonl", "tasks_new.jsonl"):
    for line in open(f, encoding="utf-8"):
        t = json.loads(line)
        example[t["id"]] = bool(re.search(re.escape(t["entry"]) + r"\s*\(", t["bn_spec"]))
two = pd.concat([first[first.lang != "bt"], confirm])
split = []
for m in METRICS[:2]:
    d = (wide(two, m).en - wide(two, m).bn).unstack("model").mean(axis=1)
    has = np.array([example[i] for i in d.index])
    a, b = d[~has].values, d[has].values
    split += [dict(group="no example", metric=m, **summary(a)), dict(group="example", metric=m, **summary(b))]
    rng = np.random.default_rng(42)
    g = a[rng.integers(0, len(a), (10000, len(a)))].mean(1) - b[rng.integers(0, len(b), (10000, len(b)))].mean(1)
    split.append(dict(group="difference", metric=m, n=len(d), diff=a.mean() - b.mean(), lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5)))
show("First two runs split by call example (post hoc)", split)

print("\n== Remedy runs, mean scores\n" + remedy.groupby("lang")[METRICS].mean().round(3).to_string())
main = METRICS[:2]
show("Table IV: first remedy run, primary", compare(exp3, "bx", "bn", main) + compare(exp3, "bt", "bn", main), 4)
show("First study, translation per model", per_model(first, [("bt", "bn")], METRICS[:2]))
show("First remedy run, secondary", compare(exp3, "bx", "bt") + compare(exp3, "bx", "bn", ["line_cov"]) + compare(exp3, "bt", "bn", ["line_cov"]))
show("First remedy run per model", per_model(exp3, [("bx", "bn"), ("bt", "bn")]), 18)
gain = []
for m in METRICS:
    w = wide(remedy, m)
    gain.append(dict(test="(bx-bn)-(ex-en)", metric=m, **summary(pooled((w.bx - w.bn) - (w.ex - w.en)))))
show("Table IV: second remedy run, primary", compare(remedy, "ex", "en", main) + gain[:2], 4)
show("Second remedy run, secondary", compare(remedy, "ex", "en", ["line_cov"]) + gain[2:] + compare(remedy, "en", "bn") + compare(remedy, "en", "bx") + compare(remedy, "ex", "bx"))
show("Second remedy run per model", per_model(remedy, [("ex", "en"), ("en", "bn")], main))

labels = pd.read_csv("taxonomy_final.csv")
counts = pd.crosstab(labels.lang, labels.label)
total = counts.sum(axis=1)
print("\n== Table III\n" + counts.to_string())
counts["ARG+FMT"] = counts.ARG + counts.FMT
print("Fisher exact p:", {c: round(float(fisher_exact([[counts[c]["bn"], total["bn"] - counts[c]["bn"]], [counts[c]["en"], total["en"] - counts[c]["en"]]])[1]), 2) for c in counts})

for name, rows in (("exp3", exp3), ("exp4", exp4)):
    path = f"results_{name}_invalid.csv"
    if os.path.exists(path):
        bad = pd.read_csv(path)
        wrong = bad.error.astype(str).str.contains(r"missing \d+ required|takes .* positional argument")
        share = wrong.groupby(bad.lang).sum() / rows.groupby("lang").n_parsed.sum() * 100
        print(f"{name}: % of extracted tests with a wrong number of arguments:", share.round(1).to_dict())
