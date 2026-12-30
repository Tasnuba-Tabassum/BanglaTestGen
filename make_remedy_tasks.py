"""Task samples and call examples used in the paper.

Check the committed files (no downloads needed):
    python make_remedy_tasks.py --check

Draw the samples again. First build the aligned pool from the three BLP-2025 Task 2 files:
    python btg_patched.py prepare --blp_file "trial.csv,dev_v2.csv,test_full.csv" --n_mbpp 970 --n_he 0 --out tasks_all.jsonl
    python make_remedy_tasks.py --pool tasks_all.jsonl
"""
import argparse, ast, json, random, re


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def remove_example(bangla):
    """Bangla text without the call example that some BLP instructions contain."""
    return re.split(r"\n\s*Ex\w*ple\s*:", bangla)[0].strip()


def call_example(task):
    """Call example in the style of the dataset, e.g. remove_words(lst, lst2).

    Only the argument types of the first gold test are used, no values and no result.
    """
    call = None
    for gold in task["gold"]:
        for node in ast.walk(ast.parse(gold)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == task["entry"]:
                call = node
                break
        if call:
            break
    kinds = {ast.List: "lst", ast.Tuple: "tup", ast.Dict: "dct", ast.Set: "st", ast.ListComp: "lst"}
    seen, names = {}, []
    for arg in call.args:
        kind = kinds.get(type(arg))
        if kind is None:
            try:
                value = ast.literal_eval(arg)
                kind = "s" if isinstance(value, str) else "b" if isinstance(value, bool) else "n"
            except Exception:
                kind = "x"
        seen[kind] = seen.get(kind, 0) + 1
        names.append(kind if seen[kind] == 1 else f"{kind}{seen[kind]}")
    return f"{task['entry']}({', '.join(names)})"


def add_conditions(task):
    """BN without example, BX = BN + example, EX = English + the same example."""
    bangla, example = remove_example(task["bn_spec"]), call_example(task)
    return dict(task, bn_spec_orig=task["bn_spec"], had_example=bangla != task["bn_spec"].strip(), bn_spec=bangla,
                bx_spec=f"{bangla}\nExample:\n{example}", ex_spec=f"{task['en_spec'].rstrip()}\nExample:\n{example}")


def check():
    saved = read("tasks_exp4.jsonl")
    for t in saved:
        new = add_conditions(dict(t, bn_spec=t["bn_spec_orig"]))
        for key in ("bn_spec", "bx_spec", "ex_spec", "had_example"):
            assert new[key] == t[key], (t["id"], key)
    ids = [{t["id"] for t in read(f)} for f in ("tasks_bt.jsonl", "tasks_new.jsonl", "tasks_exp4.jsonl")]
    assert [len(i) for i in ids] == [90, 90, 90] and len(set.union(*ids)) == 270
    first = read("tasks_bt.jsonl") + read("tasks_new.jsonl")
    print("OK: rule reproduces all", len(saved), "remedy tasks; the three samples do not overlap")
    print("Bangla texts with a call example in the first two samples:",
          sum(remove_example(t["bn_spec"]) != t["bn_spec"].strip() for t in first), "of", len(first))


def draw(pool_file):
    pool = read(pool_file)
    used = {t["id"] for t in read("tasks_bt.jsonl")}
    for seed, name, convert in ((2027, "tasks_new_redrawn.jsonl", False), (2028, "tasks_remedy_redrawn.jsonl", True)):
        rest = sorted((t for t in pool if t["id"] not in used), key=lambda t: t["id"])
        sample = random.Random(seed).sample(rest, 90)
        used |= {t["id"] for t in sample}
        write(name, [add_conditions(t) for t in sample] if convert else sample)
        print("written", name)
    print("The BT text of the remedy tasks comes from: python btg_patched.py backtranslate ...")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--pool")
    a = p.parse_args()
    draw(a.pool) if a.pool else check()
