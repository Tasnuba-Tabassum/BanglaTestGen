"""Section IV-E: tests that call the function more than once (only Mistral writes them).

    python check_bundled_tests.py

Runs model-written tests, so use a sandbox such as Colab. Takes a few minutes.
"""
import ast, json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from btg_patched import SHIM, extract_tests, run_tests

RUNS = {"first": (["gens.jsonl"], "tasks_bt.jsonl", ["results_all.csv"]),
        "confirmatory": (["gens_new.jsonl"], "tasks_new.jsonl", ["results_new.csv"]),
        "third": (["gens_exp3_all.jsonl", "gens_exp4.jsonl"], "tasks_exp4.jsonl", ["results_exp3.csv", "results_exp4.csv"])}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def describe(test, entry):
    """(written inside a unittest class, number of calls to the function under test)"""
    in_class = test.startswith(SHIM)
    node = ast.parse(test[len(SHIM):] if in_class else test)
    if in_class:
        name = re.search(r"_o\.(\w+)\(\)\s*$", test).group(1)
        node = [f for c in node.body if isinstance(c, ast.ClassDef) for f in c.body
                if isinstance(f, ast.FunctionDef) and f.name == name][-1]
    calls = sum(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == entry for c in ast.walk(node))
    return in_class, calls


def pooled_gap(rows, column):
    w = rows.pivot_table(index=["task_id", "model"], columns="lang", values=column)
    return (w.en - w.bn).unstack("model").mean(axis=1).dropna()


def main():
    for name, (gen_files, task_file, score_files) in RUNS.items():
        tasks = {t["id"]: t for t in read(task_file)}
        scores = pd.concat([pd.read_csv(f) for f in score_files])
        scores = scores[scores.lang.isin(["en", "bn"])].copy()
        keep = set(scores.task_id)
        gens = [g for f in gen_files for g in read(f) if g["task_id"] in keep and g["lang"] in ("en", "bn")]

        def work(g):
            t = tasks[g["task_id"]]
            tests = extract_tests(g["raw"], t["entry"])[0]
            info = [describe(x, t["entry"]) for x in tests]
            if "Mistral" not in g["model"]:
                assert all(calls == 1 or not cls for cls, calls in info)
                return [(g["task_id"], g["model"], g["lang"], cls, calls > 1 and cls, None) for cls, calls in info]
            setup = t["setup"] + "\n" if t["setup"] else ""
            res = run_tests(setup + t["reference"], tests)["results"]
            return [(g["task_id"], g["model"], g["lang"], cls, calls > 1, bool(r[0])) for (cls, calls), r in zip(info, res)]

        with ThreadPoolExecutor(8) as pool:
            d = pd.DataFrame([x for out in pool.map(work, gens) for x in out], columns=["task_id", "model", "lang", "in_class", "bundled", "valid"])
        m = d[d.model.str.contains("Mistral")]
        print(f"\n== {name}: Mistral, % of extracted tests")
        print((m.groupby("lang")[["in_class", "bundled"]].mean() * 100).round(1).to_string())
        single = m[~m.bundled].assign(valid=lambda x: x.valid.astype(float)).groupby(["task_id", "lang"]).valid.mean()
        is_m = scores.model.str.contains("Mistral")
        index = pd.MultiIndex.from_arrays([scores.task_id[is_m], scores.lang[is_m]])
        scores["single"] = scores.validity
        # no extracted test at all: validity stays 0; only bundled tests: no value, the other models are averaged
        scores.loc[is_m, "single"] = np.where(scores.n_parsed[is_m] > 0, single.reindex(index).values, 0)
        for column, label in (("validity", "all tests"), ("single", "without bundled tests")):
            gap = pooled_gap(scores, column)
            print(f"pooled validity gap, {label}: {gap.mean():.4f} (n={len(gap)}, p={wilcoxon(gap).pvalue:.4f})")


if __name__ == "__main__":
    main()
