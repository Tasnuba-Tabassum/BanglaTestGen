#!/usr/bin/env python3
"""BanglaTestGen pipeline: LLM unit-test generation from Bangla vs English specs.

Subcommands (run in this order):
  inspect          look at columns of a dataset file / HF dataset
  prepare          build tasks.jsonl (align en/bn, validate gold, sample)
  generate         ask a model for tests (resumable, greedy)
  backtranslate    optional 3rd condition: Bangla -> English spec
  evaluate         validity + mutation score + coverage per generation
  sample-invalid   random invalid tests for manual error taxonomy
  analyze          paired stats, Holm correction, bootstrap CI
  selftest         end-to-end check with a mock model (no GPU, no data)

WARNING: evaluate/prepare execute model-written and dataset code. Run in Colab/Kaggle
or a container, never on a machine with files you care about.
"""
import argparse, ast, copy, csv, json, os, random, re, subprocess, sys, tempfile, textwrap
from collections import defaultdict

SEED = 42
N_TESTS_ASKED = 8
MAX_MUTANTS = 30
TEST_TIMEOUT = 3      # seconds per test
PROC_TIMEOUT = 40     # seconds per subprocess

# ----------------------------------------------------------------------------- runner
RUNNER = r'''
import sys, json, signal, dis, types
data = json.load(sys.stdin)
code, tests, trace = data["code"], data["tests"], data["trace"]
LINES = set()
def collect(co):
    return {l for _, l in dis.findlinestarts(co) if l is not None}
def allcodes(co):
    yield co
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            yield from allcodes(c)
class TO(Exception): pass
def h(*a): raise TO()
signal.signal(signal.SIGALRM, h)
ns = {"__name__": "ref"}
out = []
hit = set()
def tracer(frame, ev, arg):
    if frame.f_code.co_filename == "<ref>":
        if ev == "line": hit.add(frame.f_lineno)
        return tracer
    return None
try:
    co = compile(code, "<ref>", "exec")
    if trace: sys.settrace(tracer)
    signal.alarm(%d)
    exec(co, ns)
    signal.alarm(0)
    sys.settrace(None)
except BaseException as e:
    sys.settrace(None)
    print(json.dumps({"defn_error": repr(e)[:200]})); sys.exit(0)
exe = set()
if trace:
    for c in allcodes(co):
        exe |= collect(c)
base = set(hit)
for t in tests:
    hit.clear(); hit |= base
    local = dict(ns)
    try:
        tc = compile(t, "<test>", "exec")
        if trace: sys.settrace(tracer)
        signal.alarm(%d)
        exec(tc, local)
        signal.alarm(0)
        ok, msg = True, ""
    except BaseException as e:
        signal.alarm(0)
        ok, msg = False, (type(e).__name__ + ": " + str(e))[:200]
    finally:
        sys.settrace(None)
    out.append([ok, msg, sorted(hit) if trace else []])
print(json.dumps({"results": out, "executable": sorted(exe)}))
''' % (TEST_TIMEOUT, TEST_TIMEOUT)

_runner_path = None
def runner_path():
    global _runner_path
    if _runner_path is None:
        d = tempfile.mkdtemp(prefix="btg_runner_")
        _runner_path = os.path.join(d, "runner.py")
        open(_runner_path, "w").write(RUNNER)
    return _runner_path

def run_tests(code, tests, trace=False):
    """Run each test (a code string) against `code`. Returns dict."""
    if not tests:
        return {"results": [], "executable": []}
    payload = json.dumps({"code": code, "tests": tests, "trace": trace})
    try:
        p = subprocess.run([sys.executable, "-I", runner_path()], input=payload,
                           capture_output=True, text=True, timeout=PROC_TIMEOUT)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:  # timeout / crash: treat every test as failed
        return {"defn_error": "PROC " + type(e).__name__,
                "results": [[False, "proc-failure", []] for _ in tests], "executable": []}

def all_pass(res):
    return "defn_error" not in res and res["results"] and all(r[0] for r in res["results"])

# ----------------------------------------------------------------------------- mutation
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.Div: ast.Mult,
       ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult, ast.Pow: ast.Mult}
CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
       ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}

UNWRAP = {"set", "sorted", "list", "tuple", "abs", "reversed", "int", "float", "str", "len", "sum", "dict"}
SWAP_NAMES = {"min": "max", "max": "min", "any": "all", "all": "any"}
SWAP_ATTRS = {"lower": "upper", "upper": "lower", "startswith": "endswith", "endswith": "startswith",
              "lstrip": "rstrip", "rstrip": "lstrip", "find": "rfind", "rfind": "find", "isdigit": "isalpha",
              "isalpha": "isdigit", "keys": "values", "values": "keys"}

class Mut(ast.NodeTransformer):
    def __init__(self, target):
        self.i, self.target, self.desc = -1, target, ""
    def _hit(self, d):
        self.i += 1
        if self.i == self.target:
            self.desc = d
            return True
        return False
    def visit_Expr(self, n):                       # never mutate docstrings
        if isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n
        self.generic_visit(n); return n
    def visit_BinOp(self, n):
        self.generic_visit(n)
        if type(n.op) in BIN and self._hit("binop"):
            n.op = BIN[type(n.op)]()
        return n
    def visit_AugAssign(self, n):
        self.generic_visit(n)
        if type(n.op) in BIN and self._hit("augassign"):
            n.op = BIN[type(n.op)]()
        return n
    def visit_Compare(self, n):
        self.generic_visit(n)
        if type(n.ops[0]) in CMP and self._hit("compare"):
            n.ops[0] = CMP[type(n.ops[0])]()
        return n
    def visit_BoolOp(self, n):
        self.generic_visit(n)
        if self._hit("boolop"):
            n.op = ast.Or() if isinstance(n.op, ast.And) else ast.And()
        return n
    def visit_UnaryOp(self, n):
        self.generic_visit(n)
        if isinstance(n.op, (ast.Not, ast.USub)) and self._hit("unary"):
            return n.operand
        return n
    def visit_Constant(self, n):
        v = n.value
        if type(v) is bool:
            if self._hit("bool"): return ast.copy_location(ast.Constant(not v), n)
        elif type(v) is int:
            if self._hit("const"): return ast.copy_location(ast.Constant(v + 1), n)
        elif type(v) is str and v:
            if self._hit("str"): return ast.copy_location(ast.Constant(v + "X"), n)
        return n
    def visit_Call(self, n):
        self.generic_visit(n)
        f = n.func
        if isinstance(f, ast.Name):
            if f.id in UNWRAP and len(n.args) == 1 and not n.keywords and self._hit("unwrap"):
                return n.args[0]
            if f.id in SWAP_NAMES and self._hit("swapfn"):
                n.func = ast.copy_location(ast.Name(SWAP_NAMES[f.id], ast.Load()), f)
        elif isinstance(f, ast.Attribute) and f.attr in SWAP_ATTRS and self._hit("swapattr"):
            f.attr = SWAP_ATTRS[f.attr]
        return n
    def visit_Break(self, n):
        return ast.copy_location(ast.Continue(), n) if self._hit("brk") else n
    def visit_Continue(self, n):
        return ast.copy_location(ast.Break(), n) if self._hit("cont") else n

def make_mutants(code, seed=SEED, cap=MAX_MUTANTS):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    counter = Mut(-1); counter.visit(copy.deepcopy(tree))
    sites = list(range(counter.i + 1))
    random.Random(seed).shuffle(sites)
    orig = ast.unparse(tree)
    seen, out = {orig}, []
    for s in sites:
        m = Mut(s); t2 = m.visit(copy.deepcopy(tree)); ast.fix_missing_locations(t2)
        try:
            src = ast.unparse(t2); compile(src, "<m>", "exec")
        except Exception:
            continue
        if src in seen:
            continue
        seen.add(src); out.append({"id": f"m{s}", "kind": m.desc, "code": src})
        if len(out) >= cap:
            break
    return out

# ----------------------------------------------------------------------------- parsing LLM output
SHIM = """
class _TC:
    def assertEqual(self, a, b, msg=None): assert a == b, msg
    assertListEqual = assertTupleEqual = assertDictEqual = assertSetEqual = assertEqual
    def assertNotEqual(self, a, b, msg=None): assert a != b, msg
    def assertCountEqual(self, a, b, msg=None): assert sorted(a, key=repr) == sorted(b, key=repr), msg
    def assertTrue(self, x, msg=None): assert x, msg
    def assertFalse(self, x, msg=None): assert not x, msg
    def assertIn(self, a, b, msg=None): assert a in b, msg
    def assertNotIn(self, a, b, msg=None): assert a not in b, msg
    def assertIs(self, a, b, msg=None): assert a is b, msg
    def assertIsNone(self, x, msg=None): assert x is None, msg
    def assertIsNotNone(self, x, msg=None): assert x is not None, msg
    def assertIsInstance(self, a, t, msg=None): assert isinstance(a, t), msg
    def assertGreater(self, a, b, msg=None): assert a > b, msg
    def assertLess(self, a, b, msg=None): assert a < b, msg
    def assertGreaterEqual(self, a, b, msg=None): assert a >= b, msg
    def assertLessEqual(self, a, b, msg=None): assert a <= b, msg
    def assertAlmostEqual(self, a, b, places=7, msg=None, delta=None):
        assert (abs(a - b) <= delta) if delta is not None else (round(abs(a - b), places) == 0), msg
    def assertRaises(self, exc, fn=None, *a, **k):
        if fn is not None:
            try: fn(*a, **k)
            except exc: return
            raise AssertionError("did not raise")
        class _Ctx:
            def __enter__(s): return s
            def __exit__(s, t, v, tb):
                if t is None: raise AssertionError("did not raise")
                return issubclass(t, exc)
        return _Ctx()
"""

def _calls(node, entry):
    return any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == entry
               for c in ast.walk(node))

def _collect(body, entry):
    """Tests from one parseable chunk of code; returns (tests, n_dropped)."""
    tests, dropped = [], 0
    tree = ast.parse(body)
    for st in tree.body:
        if isinstance(st, ast.Assert):
            if _calls(st, entry): tests.append(ast.get_source_segment(body, st))
        elif isinstance(st, ast.ClassDef):
            cls = copy.deepcopy(st); cls.bases = [ast.Name("_TC", ast.Load())]; cls.keywords = []
            cls.decorator_list = []
            src = ast.unparse(cls)
            has_setup = any(isinstance(x, ast.FunctionDef) and x.name == "setUp" for x in st.body)
            for fn in st.body:
                if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test") and _calls(fn, entry):
                    call = f"_o = {st.name}()\n" + ("_o.setUp()\n" if has_setup else "") + f"_o.{fn.name}()"
                    tests.append(SHIM + "\n" + src + "\n" + call)
        elif isinstance(st, ast.FunctionDef) and st.name.startswith("test"):
            if _calls(st, entry): tests.append(ast.unparse(st) + f"\n{st.name}()")
        elif isinstance(st, (ast.Import, ast.ImportFrom, ast.If)):
            continue
        else:
            dropped += 1          # e.g. the model's own definition of the function under test (never run)
    return tests, dropped

def _blocks(body):
    """Split code into top-level blocks (a column-0 line plus its indented / blank continuation)."""
    out, cur = [], []
    for ln in body.splitlines():
        top = ln[:1] not in ("", " ", "\t") and not ln.startswith(("#", ")", "]", "}"))
        if top and cur:
            out.append("\n".join(cur)); cur = []
        cur.append(ln)
    if cur: out.append("\n".join(cur))
    return out

def extract_tests(text, entry):
    """Return (tests, n_dropped). A test = one top-level `assert` calling `entry`, or one test method/function
    (unittest class via a lenient shim, or pytest-style `def test_*`). Same rule for every model and language.
    If the whole block does not parse (e.g. a stub function with no body), each top-level block is parsed
    on its own and unparseable blocks are dropped and counted."""
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, flags=re.S)
    body = max(m, key=len) if m else text
    try:
        tests, dropped = _collect(body, entry)
    except SyntaxError:
        tests, dropped = [], 0
        for blk in _blocks(body):
            lines, ok = blk.splitlines(), False
            for k in range(6):                      # a cut-off last line: drop up to 5 trailing lines
                try:
                    t, d = _collect("\n".join(lines[:len(lines) - k]), entry)
                    tests += t; dropped += d + k; ok = True
                    break
                except SyntaxError:
                    continue
            if not ok:
                dropped += 1
    seen, uniq = set(), []
    for t in tests:
        if t and t not in seen:
            seen.add(t); uniq.append(t)
    return uniq, dropped

# ----------------------------------------------------------------------------- IO helpers
def read_table(path):
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if path.endswith(".json"):
        d = json.load(open(path, encoding="utf-8"))
        return d if isinstance(d, list) else list(d.values())
    if path.endswith(".csv"):
        return list(csv.DictReader(open(path, encoding="utf-8")))
    if path.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    raise SystemExit(f"unsupported file type: {path}")

def load_hf(name, config=None, split=None):
    from datasets import load_dataset
    ds = load_dataset(name, config) if config else load_dataset(name)
    rows = []
    for sp in ([split] if split else ds.keys()):
        rows += [dict(r) for r in ds[sp]]
    return rows

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ----------------------------------------------------------------------------- prepare
def entry_from_gold(reference, first_test):
    """Function name + arity taken from the first gold test (no expected value leaked)."""
    defined = {n.name for n in ast.walk(ast.parse(reference)) if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(ast.parse(first_test)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in defined:
            return n.func.id, len(n.args) + len(n.keywords)
    return None, None

def build_mbpp(args):
    en = load_hf("google-research-datasets/mbpp", "full") if not args.mbpp_en_file else read_table(args.mbpp_en_file)
    bn = read_table(args.mbpp_bn_file)
    en_by = {int(r["task_id"]): r for r in en}
    out, miss = [], 0
    for k, r in enumerate(bn):
        tid = int(r[args.mbpp_bn_id]) if args.mbpp_bn_id else sorted(en_by)[k]
        e = en_by.get(tid)
        if not e:
            miss += 1; continue
        gold = list(e["test_list"]) + list(e.get("challenge_test_list") or [])
        setup = ((e.get("test_imports") and "\n".join(e["test_imports"])) or "") + "\n" + (e.get("test_setup_code") or "")
        name, ar = entry_from_gold(e["code"], gold[0])
        if not name:
            continue
        out.append({"id": f"mbpp-{tid}", "source": "mbpp", "en_spec": e["text"],
                    "bn_spec": r[args.mbpp_bn_text], "topic": r.get(args.mbpp_bn_topic, "") if args.mbpp_bn_topic else "",
                    "reference": e["code"], "setup": setup.strip(), "gold": gold,
                    "entry": name, "arity": ar})
    print(f"MBPP aligned: {len(out)} (unmatched ids: {miss})")
    return out

def build_he(args):
    en = load_hf("openai/openai_humaneval") if not args.he_en_file else read_table(args.he_en_file)
    bn = read_table(args.he_bn_file)
    en_by = {r["task_id"]: r for r in en}
    out = []
    for k, r in enumerate(bn):
        tid = r[args.he_bn_id] if args.he_bn_id else en[k]["task_id"]
        e = en_by.get(tid)
        if not e:
            continue
        ref = e["prompt"] + e["canonical_solution"]
        gold = [e["test"] + f"\ncheck({e['entry_point']})"]
        out.append({"id": tid.replace("/", "-").lower(), "source": "humaneval",
                    "en_spec": e["prompt"], "bn_spec": r[args.he_bn_text], "topic": "",
                    "reference": ref, "setup": "", "gold": gold,
                    "entry": e["entry_point"], "arity": None})
    print(f"HumanEval aligned: {len(out)}")
    return out

def _norm_assert(a):
    return re.sub(r"\s+", "", a)

def parse_test_list(tl):
    """CSV cells hold the list as a string, sometimes wrapped in extra quotes. Unwrap until it is a list."""
    for _ in range(4):
        if isinstance(tl, (list, tuple)):
            return [str(x) for x in tl]
        if not isinstance(tl, str):
            break
        t = tl.strip()
        try:
            tl = json.loads(t)
        except Exception:
            try:
                tl = ast.literal_eval(t)
            except Exception:
                break
    return None

def build_blp(args):
    """BLP-2025 Task-2 files (id, instruction, [response], test_list). Align to English MBPP via the tests."""
    en = load_hf("google-research-datasets/mbpp", "full") if not args.mbpp_en_file else read_table(args.mbpp_en_file)
    index = {}
    for e in en:
        index[frozenset(_norm_assert(g) for g in e["test_list"])] = e
    out, seen_ids = [], set()
    for path in args.blp_file.split(","):
        rows = read_table(path.strip())
        n_exact = n_fuzzy = n_none = n_bad = 0
        examples = []
        for r in rows:
            tl = parse_test_list(r["test_list"])
            if not tl:
                n_bad += 1; continue
            key = frozenset(_norm_assert(g) for g in tl)
            e = index.get(key)
            if e is not None:
                n_exact += 1
            else:                                   # fuzzy: share at least 2 identical asserts
                best = max(index.items(), key=lambda kv: len(kv[0] & key))
                if len(best[0] & key) >= 2:
                    e = best[1]; n_fuzzy += 1
                else:
                    n_none += 1
                    if len(examples) < 3: examples.append(tl[:1])
                    continue
            tid = e["task_id"]
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            gold = list(e["test_list"]) + list(e.get("challenge_test_list") or [])
            setup = ((e.get("test_imports") and "\n".join(e["test_imports"])) or "") + "\n" + (e.get("test_setup_code") or "")
            name, ar = entry_from_gold(e["code"], gold[0])
            if not name:
                continue
            out.append({"id": f"mbpp-{tid}", "source": "mbpp", "en_spec": e["text"],
                        "bn_spec": r[args.blp_text], "topic": "", "reference": e["code"],
                        "setup": setup.strip(), "gold": gold, "entry": name, "arity": ar,
                        "blp_file": os.path.basename(path.strip())})
        print(f"{path}: rows={len(rows)} exact={n_exact} fuzzy={n_fuzzy} unmatched={n_none} unparsable={n_bad}")
        if examples: print("  unmatched examples:", examples)
    print(f"BLP total aligned (unique MBPP ids): {len(out)}")
    return out

def cmd_prepare(args):
    pool = []
    if args.blp_file: pool += build_blp(args)
    if args.mbpp_bn_file: pool += build_mbpp(args)
    if args.he_bn_file: pool += build_he(args)
    for t in pool[:2] + pool[-2:]:   # eyeball alignment
        print("--- spot check", t["id"], "\nEN:", t["en_spec"][:200].replace("\n", " "), "\nBN:", t["bn_spec"][:200].replace("\n", " "))
    kept, excluded = [], []
    for t in pool:
        pre = (t["setup"] + "\n") if t["setup"] else ""
        res = run_tests(pre + t["reference"], [pre + g if t["source"] == "mbpp" else g for g in t["gold"]])
        # exclusion rule (pre-registered): every gold test must pass on the reference solution
        if all_pass(res) and ("defn_error" not in res):
            kept.append(t)
        else:
            excluded.append((t["id"], "gold-fails-on-reference"))
    if args.exclude_topics:
        bad = {s.strip().lower() for s in args.exclude_topics.split(",")}
        before = len(kept)
        kept2 = [t for t in kept if t["topic"].strip().lower() not in bad]
        excluded += [(t["id"], "excluded-topic") for t in kept if t not in kept2]
        kept = kept2
    rng = random.Random(SEED)
    by_src = defaultdict(list)
    for t in kept: by_src[t["source"]].append(t)
    chosen = []
    for src, n in (("mbpp", args.n_mbpp), ("humaneval", args.n_he)):
        pool_s = by_src.get(src, [])
        groups = defaultdict(list)
        for t in pool_s: groups[t["topic"] or "_"].append(t)
        for g in groups.values(): rng.shuffle(g)
        pick, keys = [], sorted(groups)
        while len(pick) < min(n, len(pool_s)):     # round-robin over topics
            for k in keys:
                if groups[k] and len(pick) < n:
                    pick.append(groups[k].pop())
        chosen += pick
    write_jsonl(args.out, chosen)
    with open(args.out + ".excluded.tsv", "w") as f:
        f.writelines(f"{a}\t{b}\n" for a, b in excluded)
    print(f"pool={len(pool)} kept={len(kept)} excluded={len(excluded)} sampled={len(chosen)} -> {args.out}")

# ----------------------------------------------------------------------------- generate
PROMPT = textwrap.dedent("""\
    You are a software tester. Write unit tests for a Python function using ONLY the specification below.
    You do not have the implementation. Do not guess hidden behaviour that the specification does not state.

    Specification:
    {spec}

    Function under test: {entry}{arity_line}

    Write exactly {n} test cases. Rules:
    - Each test is ONE line of the form: assert {entry}(...) == expected_value
    - Cover normal cases and edge cases (empty, zero, negative, boundary) where the specification allows.
    - Output a single ```python code block and nothing else (no explanation, no function definition).
    """)

def build_prompt(task, lang):
    spec = task[f"{lang}_spec"]
    arity_line = f" (takes {task['arity']} argument(s))" if task.get("arity") else ""
    return PROMPT.format(spec=spec.strip(), entry=task["entry"], arity_line=arity_line, n=N_TESTS_ASKED)

def make_backend(kind, model):
    if kind == "mock":
        def gen(prompt, task, lang):
            rng = random.Random(hash((task["id"], lang)) & 0xffff)
            lines = []
            for g in task["gold"][:N_TESTS_ASKED]:
                if not g.startswith("assert"):
                    continue
                if rng.random() < (0.45 if lang == "bn" else 0.15):   # corrupt the expected value
                    g = re.sub(r"==\s*(-?\d+)", lambda m: "== %d" % (int(m.group(1)) + 1), g, count=1)
                lines.append(g)
            return "```python\n" + "\n".join(lines) + "\n```"
        return gen
    if kind == "hf":
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(model)
        m = AutoModelForCausalLM.from_pretrained(
            model, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
        def gen(prompt, task, lang):
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True, tokenize=False, **({'enable_thinking': False} if 'qwen3' in model.lower() else {}))
            inp = tok(text, return_tensors="pt", add_special_tokens=False).to(m.device)
            out = m.generate(**inp, max_new_tokens=1024, do_sample=False,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen
    if kind == "ollama":
        import requests
        def gen(prompt, task, lang):
            r = requests.post("http://localhost:11434/api/chat", timeout=600, json={
                "model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "seed": SEED, "num_predict": 1024}})
            return r.json()["message"]["content"]
        return gen
    raise SystemExit("unknown backend")

def cmd_generate(args):
    tasks = read_jsonl(args.tasks)
    if args.limit: tasks = tasks[:args.limit]
    done = {(r["model"], r["lang"], r["task_id"]) for r in read_jsonl(args.out)}
    gen = make_backend(args.backend, args.model)
    with open(args.out, "a", encoding="utf-8") as f:
        for i, t in enumerate(tasks):
            for lang in args.langs.split(","):
                key = (args.model, lang, t["id"])
                if key in done: continue
                if f"{lang}_spec" not in t: continue
                raw = gen(build_prompt(t, lang), t, lang)
                f.write(json.dumps({"model": args.model, "lang": lang, "task_id": t["id"], "raw": raw},
                                   ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i+1}/{len(tasks)}] {t['id']}", flush=True)

def cmd_backtranslate(args):
    tasks = read_jsonl(args.tasks)
    gen = make_backend(args.backend, args.model)
    for t in tasks:
        if "bt_spec" in t: continue
        p = ("Translate the following Bangla programming-task description into English. Be faithful: keep every number, "
             "condition and example exactly. Keep any code unchanged. Output only the translation.\n\n" + t["bn_spec"])
        t["bt_spec"] = gen(p, t, "bt") if args.backend != "mock" else t["en_spec"]
        print("bt", t["id"], flush=True)
    write_jsonl(args.out, tasks)

# ----------------------------------------------------------------------------- evaluate
def cmd_evaluate(args):
    tasks = {t["id"]: t for t in read_jsonl(args.tasks)}
    gens = read_jsonl(args.gens)
    by_task = defaultdict(list)
    for g in gens: by_task[g["task_id"]].append(g)
    rows, invalid_rows, skipped = [], [], []
    for tid, gl in by_task.items():
        t = tasks[tid]
        pre = (t["setup"] + "\n") if t["setup"] else ""
        parsed = {}
        for g in gl:
            parsed[id(g)] = extract_tests(g["raw"], t["entry"])
        U = sorted({x for g in gl for x in parsed[id(g)][0]})
        ref = run_tests(pre + t["reference"], U, trace=True)
        if "defn_error" in ref and U:
            skipped.append((tid, "reference-failed-to-load")); continue
        exe = set(ref.get("executable", []))
        valid = {u: r[0] for u, r in zip(U, ref["results"])}
        err = {u: r[1] for u, r in zip(U, ref["results"])}
        cov = {u: set(r[2]) for u, r in zip(U, ref["results"])}
        # mutants killable by the gold tests = denominator (proxy for non-equivalent mutants)
        muts = make_mutants(t["reference"])
        killable = []
        gold_tests = [pre + x if t["source"] == "mbpp" else x for x in t["gold"]]
        for m in muts:
            r = run_tests(pre + m["code"], gold_tests)
            if "defn_error" in r or not all_pass(r):
                killable.append(m)
        if not killable:
            skipped.append((tid, "no-killable-mutants")); continue
        vt = [u for u in U if valid[u]]
        killed_by = {u: set() for u in vt}
        for m in killable:
            r = run_tests(pre + m["code"], vt)
            if "defn_error" in r:
                for u in vt: killed_by[u].add(m["id"])
            else:
                for u, rr in zip(vt, r["results"]):
                    if not rr[0]: killed_by[u].add(m["id"])
        for g in gl:
            tests, dropped = parsed[id(g)]
            v = [x for x in tests if valid[x]]
            kset = set().union(*[killed_by[x] for x in v]) if v else set()
            lines = set().union(*[cov[x] for x in v]) if v else set()
            rows.append({
                "model": g["model"], "lang": g["lang"], "task_id": tid, "source": t["source"],
                "n_parsed": len(tests), "n_dropped_nonassert": dropped, "n_valid": len(v),
                "validity": len(v) / len(tests) if tests else 0.0,
                "n_killable": len(killable), "n_killed": len(kset),
                "mutation_score": len(kset) / len(killable),
                "line_cov": (len(lines & exe) / len(exe)) if exe else "",
            })
            for x in tests:
                if not valid[x]:
                    invalid_rows.append({"model": g["model"], "lang": g["lang"], "task_id": tid,
                                         "test": x, "error": err[x]})
        print("evaluated", tid, flush=True)
    keys = list(rows[0].keys()) if rows else []
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    with open(args.out.replace(".csv", "_invalid.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["model", "lang", "task_id", "test", "error"]); w.writeheader(); w.writerows(invalid_rows)
    with open(args.out.replace(".csv", "_skipped.tsv"), "w") as f:
        f.writelines(f"{a}\t{b}\n" for a, b in skipped)
    print(f"{len(rows)} generations evaluated, {len(invalid_rows)} invalid tests, {len(skipped)} tasks skipped")

def cmd_sample_invalid(args):
    rows = list(csv.DictReader(open(args.invalid, encoding="utf-8")))
    random.Random(SEED).shuffle(rows)
    rows = rows[:args.n]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) + ["label", "label2"]); w.writeheader()
        for r in rows: w.writerow({**r, "label": "", "label2": ""})   # two annotators -> kappa
    print("labels to fill:", args.out)

# ----------------------------------------------------------------------------- analyze
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); mx = 0.0
    for rank, i in enumerate(order):
        mx = max(mx, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = mx
    return adj

def cliffs_delta(a, b):
    gt = sum(1 for x in a for y in b if x > y); lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))

def boot_ci(diff, n=10000, seed=SEED):
    rng = random.Random(seed); m = len(diff)
    means = sorted(sum(diff[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]

def cmd_analyze(args):
    from scipy.stats import wilcoxon
    rows = list(csv.DictReader(open(args.results, encoding="utf-8")))
    data = defaultdict(dict)
    for r in rows:
        data[(r["model"], r["lang"])][r["task_id"]] = r
    models = sorted({m for m, _ in data})
    metrics = ["validity", "mutation_score"] + (["line_cov"] if args.coverage else [])
    out, tests = [], []
    for m in models:
        for base in [b for b in args.compare.split(",")]:
            if (m, base) not in data or (m, "bn") not in data: continue
            common = sorted(set(data[(m, base)]) & set(data[(m, "bn")]))
            for met in metrics:
                a = [float(data[(m, base)][t][met] or 0) for t in common]
                b = [float(data[(m, "bn")][t][met] or 0) for t in common]
                diff = [x - y for x, y in zip(a, b)]
                try: p = wilcoxon(a, b, zero_method="wilcox").pvalue if any(diff) else 1.0
                except ValueError: p = 1.0
                lo, hi = boot_ci(diff)
                tests.append((m, base, met, len(common), sum(a)/len(a), sum(b)/len(b), sum(diff)/len(diff), lo, hi, p, cliffs_delta(a, b)))
    adj = holm([t[9] for t in tests]) if tests else []
    lines = [f"| model | vs | metric | n | mean(base) | mean(bn) | diff | 95% CI | p | p_Holm | Cliff d | within ±{args.margin:.2f} |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, pa in zip(tests, adj):
        eq = "yes" if (t[7] > -args.margin and t[8] < args.margin) else "no"
        lines.append(f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]:.3f} | {t[5]:.3f} | {t[6]:+.3f} | [{t[7]:+.3f}, {t[8]:+.3f}] | {t[9]:.4f} | {pa:.4f} | {t[10]:+.2f} | {eq} |")
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n'diff' = base minus Bangla. Positive diff = Bangla is worse. Empty-suite generations count as 0.")

# ----------------------------------------------------------------------------- selftest
def cmd_selftest(_):
    d = tempfile.mkdtemp(prefix="btg_selftest_"); print("workdir", d)
    tasks = []
    defs = [("add", "def add(a,b):\n    return a+b", ["assert add(1,2)==3", "assert add(-1,1)==0", "assert add(0,0)==0", "assert add(10,5)==15"], 2),
            ("maxof", "def maxof(a,b):\n    if a-b>0:\n        return a\n    return b", ["assert maxof(1,2)==2", "assert maxof(5,3)==5", "assert maxof(4,4)==4", "assert maxof(-1,-2)==-1"], 2),
            ("is_even", "def is_even(n):\n    return n%2==0", ["assert is_even(2)==True", "assert is_even(3)==False", "assert is_even(0)==True", "assert is_even(-4)==True"], 1),
            ("fact", "def fact(n):\n    r=1\n    for i in range(2,n+1):\n        r*=i\n    return r", ["assert fact(0)==1", "assert fact(5)==120", "assert fact(1)==1", "assert fact(3)==6"], 1),
            ("clamp", "def clamp(x,lo,hi):\n    if x<lo:\n        return lo+0\n    if x>hi:\n        return hi\n    return x", ["assert clamp(5,0,10)==5", "assert clamp(-1,0,10)==0", "assert clamp(11,0,10)==10", "assert clamp(0,0,10)==0"], 3)]
    for i in range(6):
        for n, code, g, ar in defs:
            tasks.append({"id": f"syn-{n}-{i}", "source": "mbpp", "en_spec": f"EN spec {n}", "bn_spec": f"BN spec {n}",
                          "topic": "", "reference": code, "setup": "", "gold": g, "entry": n, "arity": ar})
    tp = os.path.join(d, "tasks.jsonl"); write_jsonl(tp, tasks)
    gp = os.path.join(d, "gens.jsonl")
    class A: pass
    a = A(); a.tasks, a.out, a.backend, a.model, a.langs, a.limit = tp, gp, "mock", "mock-model", "en,bn", 0
    cmd_generate(a)
    a = A(); a.tasks, a.gens, a.out = tp, gp, os.path.join(d, "results.csv"); cmd_evaluate(a)
    a = A(); a.results, a.out, a.compare, a.margin, a.coverage = os.path.join(d, "results.csv"), os.path.join(d, "analysis.md"), "en", 0.05, True
    cmd_analyze(a)
    a = A(); a.invalid, a.out, a.n = os.path.join(d, "results_invalid.csv"), os.path.join(d, "taxonomy.csv"), 10
    cmd_sample_invalid(a)
    # unit checks of the pieces
    assert len(make_mutants(defs[0][1])) >= 1
    t, _ = extract_tests("blah\n```python\nassert add(1,2)==3\nassert add(2,2)==5\nprint(1)\n```", "add")
    assert len(t) == 2, t
    r = run_tests(defs[0][1], t); assert [x[0] for x in r["results"]] == [True, False], r
    r = run_tests("def add(a,b):\n    while True: pass", ["assert add(1,2)==3"]); assert r["results"][0][0] is False
    print("SELFTEST OK")

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("inspect"); p.add_argument("source", help="file path or hf:NAME[:CONFIG]")
    p = sp.add_parser("prepare")
    p.add_argument("--mbpp_bn_file"); p.add_argument("--mbpp_bn_id", default=""); p.add_argument("--mbpp_bn_text", default="text")
    p.add_argument("--mbpp_bn_topic", default=""); p.add_argument("--mbpp_en_file", default="")
    p.add_argument("--he_bn_file"); p.add_argument("--he_bn_id", default=""); p.add_argument("--he_bn_text", default="prompt")
    p.add_argument("--he_en_file", default="")
    p.add_argument("--blp_file", default="", help="BLP-2025 Task2 json/jsonl/csv"); p.add_argument("--blp_text", default="instruction")
    p.add_argument("--n_mbpp", type=int, default=60); p.add_argument("--n_he", type=int, default=30)
    p.add_argument("--exclude_topics", default="", help="comma list, e.g. 'file i/o'"); p.add_argument("--out", default="tasks.jsonl")
    p = sp.add_parser("generate")
    p.add_argument("--tasks", default="tasks.jsonl"); p.add_argument("--out", default="gens.jsonl")
    p.add_argument("--backend", choices=["hf", "ollama", "mock"], required=True); p.add_argument("--model", required=True)
    p.add_argument("--langs", default="en,bn"); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("backtranslate")
    p.add_argument("--tasks", default="tasks.jsonl"); p.add_argument("--out", default="tasks_bt.jsonl")
    p.add_argument("--backend", choices=["hf", "ollama", "mock"], required=True); p.add_argument("--model", required=True)
    p = sp.add_parser("evaluate"); p.add_argument("--tasks", default="tasks.jsonl"); p.add_argument("--gens", default="gens.jsonl"); p.add_argument("--out", default="results.csv")
    p = sp.add_parser("sample-invalid"); p.add_argument("--invalid", default="results_invalid.csv"); p.add_argument("--n", type=int, default=40); p.add_argument("--out", default="taxonomy.csv")
    p = sp.add_parser("analyze"); p.add_argument("--results", default="results.csv"); p.add_argument("--out", default="analysis.md")
    p.add_argument("--compare", default="en", help="baseline langs vs bn, e.g. en or en,bt"); p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--coverage", action="store_true")
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "inspect":
        if a.source.startswith("hf:"):
            parts = a.source[3:].split(":"); rows = load_hf(parts[0], parts[1] if len(parts) > 1 else None)
        else:
            rows = read_table(a.source)
        print(len(rows), "rows; columns:", list(rows[0].keys())); print(json.dumps(rows[0], ensure_ascii=False, default=str)[:800])
    else:
        {"prepare": cmd_prepare, "generate": cmd_generate, "backtranslate": cmd_backtranslate, "evaluate": cmd_evaluate,
         "sample-invalid": cmd_sample_invalid, "analyze": cmd_analyze, "selftest": cmd_selftest}[a.cmd](a)

if __name__ == "__main__":
    main()
