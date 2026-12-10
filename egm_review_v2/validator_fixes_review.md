[0m
> build · nvidia/nemotron-3-ultra-550b-a55b
[0m→ [0mSkill "ocr-review" 
> build · nvidia/nemotron-3-ultra-550b-a55b
[0m$ [0mocr delegate preview
# Files (3 reviewable / 4 total)
- mode: workspace
- total_insertions: 59
- total_deletions: 24
  - `llm_judge/run_judge.sh` [modified] +7/-3
  - `llm_judge/score_judge.py` [modified] +15/-6
  - `strong_baselines.py` [modified] +37/-15
~~- `.commandcode/taste/taste.md` [added] +0/-0 (excluded: unsupported_ext)~~
> build · nvidia/nemotron-3-ultra-550b-a55b
[0m$ [0mocr delegate rule llm_judge/score_judge.py
### Rule Group 1: system / **/*.{py,pyi,ipynb}
Applies to:
- llm_judge/score_judge.py
#### Content
> Favor precision over recall: only raise an issue when you are confident it is a real defect, and stay silent when the surrounding context is unclear — a false alarm costs more reviewer trust than a missed minor issue. Treat security and correctness findings as blocking, and style or idiom suggestions as non-blocking.
#### Obvious Typos or Spelling Errors
- Spelling errors in variable, function, class, or module names at their declaration sites; do not report spelling errors at reference sites, as these are determined by the declaration
- Strings in log messages or exception messages containing spelling errors that affect readability
#### Dead Code
- Code blocks that can never be reached (e.g., branches where the condition is always false, code after a `return`, `raise`, `break`, or `continue`)
- Variables, imports, or function parameters that are declared but never read or referenced
- Large blocks of commented-out code with no apparent intent to preserve
- Do not report unused imports, variables, or parameters in `.pyi` stub files; a stub declares an interface it never executes, so re-exported imports, annotation-only declarations, and unreferenced parameter names are expected rather than dead
#### Mutable Default Arguments and Shared State
- Mutable default arguments such as `def f(x=[])` or `def f(x={})`; the default is created once and shared across every call. Default to `None` and build the value inside the body
- Class-level mutable attributes shared unintentionally across instances when a per-instance value was intended
- Module-level mutable globals (lists, dicts, caches) mutated across requests or threads, retaining state in ways that surprise the caller
- Closures that capture a loop variable by reference and all end up seeing its final value
- Do not report when the function never mutates the argument, or when the shared default is a deliberate, documented cache or sentinel
#### Boundary and Edge-Case Handling
- Empty inputs assumed to be non-empty: indexing `xs[0]`, `max()`/`min()`, or slicing without first handling the empty `list`, `str`, `dict`, or iterator
- Off-by-one and out-of-range access on indices, ranges, or slices, especially at the first/last element
- `None` reaching code that assumes a value, when an upstream call or default can legitimately return `None` (confirm the data source with `file_read` before flagging)
- Comparing floats for exact equality with `==`; use `math.isclose` or an explicit tolerance, since floating-point results are not exact
- Integer/float and division assumptions: unintended truncation with `//`, or `ZeroDivisionError` when a divisor can be zero
- Heterogeneous or unexpected element types in a collection that the code assumes are uniform (e.g., mixing `None`, numbers, and strings)
- Dictionary access by key without handling the missing-key case (`d[k]` vs `d.get(k)`), or set/dict operations that assume a key is present
- Do not report edge cases that a caller or type contract has already ruled out, or inputs that cannot occur given validated boundaries upstream
#### Error Handling and Exceptions
- Bare `except:` swallows everything, including `KeyboardInterrupt` and `SystemExit`; catch `except Exception` at minimum, and prefer the specific exception types you expect
- `except Exception` that is still broader than the failure being handled; narrow it to the exceptions actually raised by the guarded call
- Exceptions caught and silently discarded (`pass`) without logging or re-raising
- Original traceback lost when re-raising; prefer `raise NewError(...) from err` to preserve the cause
- Broad `try` blocks that wrap far more than the line that can actually fail, hiding where the error originates
- `assert` used for runtime validation of external input — assertions are stripped under `python -O`
#### Identity and Equality Comparisons
- Using `is`/`is not` to compare against literals such as strings, numbers, or tuples; this relies on implementation-specific interning rather than value equality — use `==` (a real correctness risk)
- Comparing against `True`/`False` with `==`, where a truthy-but-not-`True` value (e.g. `1`, a non-empty container) would compare unequal; prefer a plain truthiness check
- Reserve `is` for identity checks against singletons and sentinels
- Comparing against `None` with `==`/`!=` rather than `is`/`is not` is a style preference; report as minor, not blocking
#### Resource Management
- Files, sockets, locks, or database connections opened without a `with` statement, risking leaks on early return or exception
- Context managers available but bypassed in favor of manual `open()`/`close()` pairs
- Resources acquired in a `try` whose `finally` cleanup is missing or incomplete on the error path
- Iterators or generators holding resources open longer than necessary
- Do not report short-lived scripts, or handles already managed by an enclosing `with` or framework-managed lifecycle (confirm the surrounding scope with `file_read` before flagging)
#### Performance
Confirm data scale and that the code is on a hot path before flagging:
- Building strings with `+=` in a loop instead of accumulating in a list and `"".join(...)`, or using an f-string
- Repeated membership tests against a `list` where a `set` or `dict` would turn O(n) lookups into O(1)
- Building a full list when a generator would avoid holding everything in memory
- Recomputing inside a loop a value that is invariant across iterations (e.g., compiling a regex, attribute lookups in hot paths)
- Passing an eagerly formatted f-string to `logging` (e.g., `logging.info(f"...")`) instead of `logging.info("%s", value)`, which defeats lazy formatting when the level is disabled
#### Concurrency and Async
Only flag concurrency issues when there is evidence of multi-threaded, multi-process, or async invocation (confirm the call context before reporting):
- CPU-bound work parallelized with `threading` under the GIL where `multiprocessing` or a process pool is the right tool (traditional CPython; free-threaded builds excepted); I/O-bound work is the case threads actually help
- Check-then-act races on shared state without a `Lock`, or non-atomic compound updates assumed to be atomic
- Blocking calls (synchronous I/O, `time.sleep`, `requests`, CPU-heavy work) inside `async def`, stalling the event loop; use the async equivalent or run them in an executor
- `asyncio` tasks created and never awaited, so exceptions are swallowed and the work may be garbage-collected before it finishes
- Shared mutable state across threads or tasks without synchronization or a thread-safe structure
Do not report local variables (each thread has its own), read-only access to shared data, or code with no evidence of concurrent use.
#### Security-Sensitive Code
Validate the data source before flagging; confirm the input is actually attacker-controlled rather than a trusted constant:
- `eval`, `exec`, or `compile` on untrusted input; this is arbitrary code execution
- `subprocess` with `shell=True` built from unsanitized input; pass an argument list and avoid the shell
- `pickle`, `marshal`, or `yaml.load` (without `SafeLoader`) on untrusted data; deserialization can execute arbitrary code
- SQL built by string concatenation or f-strings instead of parameterized queries
- Secrets, tokens, passwords, or PII written to logs or committed in source
- Weak or misused cryptography (`hashlib.md5`/`sha1` for passwords, `random` for security tokens); use `secrets` and vetted libraries
- Untrusted file paths joined without validation, allowing path traversal
[0m$ [0mocr delegate rule llm_judge/run_judge.sh
### Rule Group 1: system / default
Applies to:
- llm_judge/run_judge.sh
#### Content
#### Correctness
Is the logic correct? Are there missing boundary conditions?
Are exceptions handled properly?
Is it thread-safe in concurrent scenarios?
#### Security
Are there security vulnerabilities such as SQL injection or XSS?
Is sensitive information handled correctly?
Is permission validation complete?
#### Performance
Are there obvious performance issues (e.g., N+1 queries, unnecessary loops)?
Are resources properly released?
#### Maintainability
Is the code clear and easy to understand?
Do names accurately express intent?
Does it follow the project’s existing code style and architecture patterns?
#### Test Coverage
Do critical logic paths have corresponding test cases?
Do test cases cover boundary conditions?
[0m$ [0mocr delegate rule strong_baselines.py
### Rule Group 1: system / **/*.{py,pyi,ipynb}
Applies to:
- strong_baselines.py
#### Content
> Favor precision over recall: only raise an issue when you are confident it is a real defect, and stay silent when the surrounding context is unclear — a false alarm costs more reviewer trust than a missed minor issue. Treat security and correctness findings as blocking, and style or idiom suggestions as non-blocking.
#### Obvious Typos or Spelling Errors
- Spelling errors in variable, function, class, or module names at their declaration sites; do not report spelling errors at reference sites, as these are determined by the declaration
- Strings in log messages or exception messages containing spelling errors that affect readability
#### Dead Code
- Code blocks that can never be reached (e.g., branches where the condition is always false, code after a `return`, `raise`, `break`, or `continue`)
- Variables, imports, or function parameters that are declared but never read or referenced
- Large blocks of commented-out code with no apparent intent to preserve
- Do not report unused imports, variables, or parameters in `.pyi` stub files; a stub declares an interface it never executes, so re-exported imports, annotation-only declarations, and unreferenced parameter names are expected rather than dead
#### Mutable Default Arguments and Shared State
- Mutable default arguments such as `def f(x=[])` or `def f(x={})`; the default is created once and shared across every call. Default to `None` and build the value inside the body
- Class-level mutable attributes shared unintentionally across instances when a per-instance value was intended
- Module-level mutable globals (lists, dicts, caches) mutated across requests or threads, retaining state in ways that surprise the caller
- Closures that capture a loop variable by reference and all end up seeing its final value
- Do not report when the function never mutates the argument, or when the shared default is a deliberate, documented cache or sentinel
#### Boundary and Edge-Case Handling
- Empty inputs assumed to be non-empty: indexing `xs[0]`, `max()`/`min()`, or slicing without first handling the empty `list`, `str`, `dict`, or iterator
- Off-by-one and out-of-range access on indices, ranges, or slices, especially at the first/last element
- `None` reaching code that assumes a value, when an upstream call or default can legitimately return `None` (confirm the data source with `file_read` before flagging)
- Comparing floats for exact equality with `==`; use `math.isclose` or an explicit tolerance, since floating-point results are not exact
- Integer/float and division assumptions: unintended truncation with `//`, or `ZeroDivisionError` when a divisor can be zero
- Heterogeneous or unexpected element types in a collection that the code assumes are uniform (e.g., mixing `None`, numbers, and strings)
- Dictionary access by key without handling the missing-key case (`d[k]` vs `d.get(k)`), or set/dict operations that assume a key is present
- Do not report edge cases that a caller or type contract has already ruled out, or inputs that cannot occur given validated boundaries upstream
#### Error Handling and Exceptions
- Bare `except:` swallows everything, including `KeyboardInterrupt` and `SystemExit`; catch `except Exception` at minimum, and prefer the specific exception types you expect
- `except Exception` that is still broader than the failure being handled; narrow it to the exceptions actually raised by the guarded call
- Exceptions caught and silently discarded (`pass`) without logging or re-raising
- Original traceback lost when re-raising; prefer `raise NewError(...) from err` to preserve the cause
- Broad `try` blocks that wrap far more than the line that can actually fail, hiding where the error originates
- `assert` used for runtime validation of external input — assertions are stripped under `python -O`
#### Identity and Equality Comparisons
- Using `is`/`is not` to compare against literals such as strings, numbers, or tuples; this relies on implementation-specific interning rather than value equality — use `==` (a real correctness risk)
- Comparing against `True`/`False` with `==`, where a truthy-but-not-`True` value (e.g. `1`, a non-empty container) would compare unequal; prefer a plain truthiness check
- Reserve `is` for identity checks against singletons and sentinels
- Comparing against `None` with `==`/`!=` rather than `is`/`is not` is a style preference; report as minor, not blocking
#### Resource Management
- Files, sockets, locks, or database connections opened without a `with` statement, risking leaks on early return or exception
- Context managers available but bypassed in favor of manual `open()`/`close()` pairs
- Resources acquired in a `try` whose `finally` cleanup is missing or incomplete on the error path
- Iterators or generators holding resources open longer than necessary
- Do not report short-lived scripts, or handles already managed by an enclosing `with` or framework-managed lifecycle (confirm the surrounding scope with `file_read` before flagging)
#### Performance
Confirm data scale and that the code is on a hot path before flagging:
- Building strings with `+=` in a loop instead of accumulating in a list and `"".join(...)`, or using an f-string
- Repeated membership tests against a `list` where a `set` or `dict` would turn O(n) lookups into O(1)
- Building a full list when a generator would avoid holding everything in memory
- Recomputing inside a loop a value that is invariant across iterations (e.g., compiling a regex, attribute lookups in hot paths)
- Passing an eagerly formatted f-string to `logging` (e.g., `logging.info(f"...")`) instead of `logging.info("%s", value)`, which defeats lazy formatting when the level is disabled
#### Concurrency and Async
Only flag concurrency issues when there is evidence of multi-threaded, multi-process, or async invocation (confirm the call context before reporting):
- CPU-bound work parallelized with `threading` under the GIL where `multiprocessing` or a process pool is the right tool (traditional CPython; free-threaded builds excepted); I/O-bound work is the case threads actually help
- Check-then-act races on shared state without a `Lock`, or non-atomic compound updates assumed to be atomic
- Blocking calls (synchronous I/O, `time.sleep`, `requests`, CPU-heavy work) inside `async def`, stalling the event loop; use the async equivalent or run them in an executor
- `asyncio` tasks created and never awaited, so exceptions are swallowed and the work may be garbage-collected before it finishes
- Shared mutable state across threads or tasks without synchronization or a thread-safe structure
Do not report local variables (each thread has its own), read-only access to shared data, or code with no evidence of concurrent use.
#### Security-Sensitive Code
Validate the data source before flagging; confirm the input is actually attacker-controlled rather than a trusted constant:
- `eval`, `exec`, or `compile` on untrusted input; this is arbitrary code execution
- `subprocess` with `shell=True` built from unsanitized input; pass an argument list and avoid the shell
- `pickle`, `marshal`, or `yaml.load` (without `SafeLoader`) on untrusted data; deserialization can execute arbitrary code
- SQL built by string concatenation or f-strings instead of parameterized queries
- Secrets, tokens, passwords, or PII written to logs or committed in source
- Weak or misused cryptography (`hashlib.md5`/`sha1` for passwords, `random` for security tokens); use `secrets` and vetted libraries
- Untrusted file paths joined without validation, allowing path traversal
> build · nvidia/nemotron-3-ultra-550b-a55b
[0m$ [0mgit diff HEAD -- llm_judge/run_judge.sh
diff --git a/llm_judge/run_judge.sh b/llm_judge/run_judge.sh
index 370145c..676fe87 100644
--- a/llm_judge/run_judge.sh
+++ b/llm_judge/run_judge.sh
@@ -1,7 +1,11 @@
 #!/bin/bash
 J="$(cd "$(dirname "$0")" && pwd)"
-one(){ b=$1; o="$J/out/$b.json"; python3 -c "import json,sys;json.load(open(sys.argv[1]))" "$o" 2>/dev/null && exit 0
-  cd "$J/jobs/$b" && commandcode -p "$(cat "$J/PROMPT.txt")" -m gpt-6-luna --skip-onboarding --no-session --permission-mode plan -t --max-turns 10 > "$o" 2> "$J/out/$b.log"; rm -rf "$J/jobs/$b/.commandcode"; echo "$b $?"; }
-export -f one; export J
+JUDGE_CLI="${JUDGE_CLI:-cmdc}"
+JUDGE_MODEL="${JUDGE_MODEL:-gpt-6-luna}"
+O="$J/out_${JUDGE_MODEL}"
+mkdir -p "$O"
+one(){ b=$1; o="$O/$b.json"; python3 -c "import json,sys;json.load(open(sys.argv[1]))" "$o" 2>/dev/null && exit 0
+export -f one; export J; export O; export JUDGE_CLI; export JUDGE_MODEL
 ls "$J/jobs" | xargs -P 5 -I{} bash -c 'one {}'
 echo ALL DONE
[0m$ [0mgit diff HEAD -- llm_judge/score_judge.py
diff --git a/llm_judge/score_judge.py b/llm_judge/score_judge.py
index dee33b9..6fa6a69 100644
--- a/llm_judge/score_judge.py
+++ b/llm_judge/score_judge.py
@@ -1,6 +1,6 @@
 """Score the blind GPT-6 Luna judge (Command Code) under protocol v2, with the same metric code as strong_baselines.py.
 Thresholds come from val scores; headline = unpaired test view. Page level is not run for the judge (cost)."""
-import glob, json, os, sys
+import argparse, glob, json, os, sys
 from pathlib import Path
 
 import numpy as np
@@ -10,9 +10,18 @@ HERE = Path(__file__).resolve().parent
 sys.path.insert(0, str(HERE.parent))
 import strong_baselines as S                               # thr_at_fpr, cell, boot, load_sets (identical metrics)
 
-tr, va, te, te_u, sb = S.load_sets(Path.home() / "Documents/chatgphish-dataset-repo", None)
+parser = argparse.ArgumentParser()
+parser.add_argument("--data-root", type=Path, default=None)
+parser.add_argument("--out-dir", type=Path, default=Path("out"))
+args = parser.parse_args()
+data_root = args.data_root or os.environ.get("CHATGPHISH_DATA_ROOT")
+if not data_root:
+out_dir = args.out_dir if args.out_dir.is_absolute() else HERE / args.out_dir
+
+tr, va, te, te_u, sb = S.load_sets(Path(data_root).expanduser(), None)
 scores, bad = {}, []
-for f in sorted(glob.glob(str(HERE / "out/b*.json"))):
+for f in sorted(glob.glob(str(out_dir / "b*.json"))):
     try:
         for r in json.load(open(f)):
             scores[r["id"]] = float(r["score"]) / 100.0
@@ -20,7 +29,7 @@ for f in sorted(glob.glob(str(HERE / "out/b*.json"))):
         bad.append(os.path.basename(f))
 need = set(va.instance_id) | set(te_u.instance_id)
 missing = sorted(need - set(scores))
-print(f"scored {len(scores & need) if isinstance(scores, set) else len(set(scores) & need)}/{len(need)}; unreadable batches {bad}; missing {len(missing)}")
+print(f"scored {len(set(scores) & need)}/{len(need)}; unreadable batches {bad}; missing {len(missing)}")
 if missing:
     sys.exit("missing scores: rerun run_judge.sh for the failed batches first")
 
@@ -40,8 +49,8 @@ m["recall_by_family_at_val_5pct_unpaired"] = {f: round(float((su[g.index] > t5).
 m["fpr_by_benign_kind_at_val_5pct_unpaired"] = {k: round(float((su[g.index] > t5).mean()), 4) for k, g in ben.groupby("benign_kind")}
 rep = {"model": "llm_judge", "model_name": "gpt-6-luna via Command Code CLI (blind, zero-shot, batches of 60, shuffled)",
        "caveat": "gpt-6-luna also wrote about 37-43% of the dataset's paraphrases", "metrics": m}
-json.dump(rep, open(HERE / "report.json", "w"), indent=2)
+json.dump(rep, open(out_dir / "report.json", "w"), indent=2)
 pd.DataFrame({"instance_id": list(va.instance_id) + list(te_u.instance_id), "split": ["val"] * len(va) + ["test_unpaired"] * len(te_u),
-              "label": list(va.label) + list(te_u.label), "score": list(sv) + list(su)}).to_csv(HERE / "scores.csv", index=False)
 h = m["headline_unpaired"]
 print(f"llm_judge: unpaired AUROC {h['auroc']} {h['auroc_ci95']} | TPR@val1% {h['tpr_at_val_1pct']} (FPR {h['fpr_at_val_1pct']}) | TPR@test1% {h['tpr_at_test_fpr_1pct']}")
[0m$ [0mgit diff HEAD -- strong_baselines.py
diff --git a/strong_baselines.py b/strong_baselines.py
index c3f20c7..e57f62f 100644
--- a/strong_baselines.py
+++ b/strong_baselines.py
@@ -1,4 +1,5 @@
 import argparse
+import contextlib
 import hashlib
 import json
 import os
@@ -20,8 +21,9 @@ from transformers import (
 
 
 NBOOT = int(os.environ.get("CHATGPHISH_NBOOT", 1000))
-RNG = np.random.default_rng(13)
-FINETUNE_BASE = os.environ.get("CHATGPHISH_FINETUNE_BASE", "distilroberta-base")  # Elephant edit: DeBERTa-v3 diverges (NaN) on Apple MPS
+DEFAULT_SEED = 13
+RNG = np.random.default_rng(DEFAULT_SEED)
+FINETUNE_BASE = os.environ.get("CHATGPHISH_FINETUNE_BASE", "microsoft/deberta-v3-base")  # Elephant edit: DeBERTa-v3 diverges (NaN) on Apple MPS
 INFERENCE_BATCH_SIZE = int(os.environ.get("CHATGPHISH_INFER_BATCH", 16))  # Elephant edit: 8 GB M2
 
 
@@ -101,6 +103,12 @@ def clear_device_cache(device):
         torch.cuda.empty_cache()
 
 
+def autocast_context(device):
+
+
 def with_special_tokens(token_ids, tokenizer):
     # Elephant edit: transformers 5.x tokenizers have no build_inputs_with_special_tokens; DeBERTa = [CLS] x [SEP]
     return [tokenizer.cls_token_id] + list(token_ids) + [tokenizer.sep_token_id]
@@ -149,8 +157,9 @@ def score_finetuned(texts, model, tokenizer, device, max_len):
                 for text in texts[start:start + INFERENCE_BATCH_SIZE]
             ]
             inputs = padded_inputs(sequences, tokenizer, device)
-            logits = model(**inputs).logits
-            scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
     return np.asarray(scores, dtype=float)
 
 
@@ -175,8 +184,9 @@ def score_protectai(texts, model, tokenizer, device):
     with torch.no_grad():
         for start in range(0, len(flat_sequences), INFERENCE_BATCH_SIZE):
             inputs = padded_inputs(flat_sequences[start:start + INFERENCE_BATCH_SIZE], tokenizer, device)
-            logits = model(**inputs).logits
-            window_scores.extend(torch.softmax(logits, dim=-1)[:, injection_id].cpu().tolist())
 
     scores = []
     offset = 0
@@ -196,8 +206,11 @@ def train_finetune(train_df, val_df, tokenizer, device, args):
     model = AutoModelForSequenceClassification.from_pretrained(
         FINETUNE_BASE,
         num_labels=2,
-    ).to(device)
-    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
 
     train_sequences = [
         encode_preserving_ends(text, tokenizer, args.max_len)
@@ -237,7 +250,8 @@ def train_finetune(train_df, val_df, tokenizer, device, args):
                     dtype=torch.long,
                     device=device,
                 )
-                loss = model(**inputs, labels=labels).loss
                 losses.append(float(loss.detach().cpu()))
                 (loss / len(group)).backward()
 
@@ -375,6 +389,9 @@ def parse_args():
     parser.add_argument("--grad-accum", type=int, default=2)
     parser.add_argument("--max-len", type=int, default=512)
     parser.add_argument("--limit", type=int)
     args = parser.parse_args()
     if args.epochs < 1 or args.batch < 1 or args.grad_accum < 1 or args.max_len < 2:
         parser.error("--epochs, --batch, --grad-accum, and --max-len must be positive")
@@ -384,16 +401,18 @@ def parse_args():
 
 
 def main():
     args = parse_args()
     started = time.time()
-    random.seed(13)
-    np.random.seed(13)
-    torch.manual_seed(13)
     if torch.cuda.is_available():
-        torch.cuda.manual_seed_all(13)
 
     device = resolve_device(args.device)
-    out_dir = args.out or Path("out") / args.model
     out_dir.mkdir(parents=True, exist_ok=True)
 
     tr, va, te, te_u, sb = load_sets(args.data_root, args.limit)
@@ -497,7 +516,10 @@ def main():
             "batch": args.batch if args.model == "finetune" else INFERENCE_BATCH_SIZE,
             "grad_accum": args.grad_accum if args.model == "finetune" else None,
             "max_len": score_max_len,
-            "seed": 13,
             "bootstrap_replicates": NBOOT,
             "limit": args.limit,
         },
> build · nvidia/nemotron-3-ultra-550b-a55b
Now let me read the full context of the changed files to do a thorough review.
[0m→ [0mRead strong_baselines.py 
[0m→ [0mRead llm_judge/score_judge.py 
[0m→ [0mRead llm_judge/run_judge.sh 
> build · nvidia/nemotron-3-ultra-550b-a55b
Now I have all the context. Let me analyze each area of concern systematically.

---

## Review Findings

### 1. `strong_baselines.py` — bf16 Autocast Use

**File: `strong_baselines.py:106-109`** — New `autocast_context` function
```python
def autocast_context(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()
```

**File: `strong_baselines.py:160-162`** — In `score_finetuned`
```python
with autocast_context(device):
    logits = model(**inputs).logits
scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
```

**File: `strong_baselines.py:187-189`** — In `score_protectai`
```python
with autocast_context(device):
    logits = model(**inputs).logits
window_scores.extend(torch.softmax(logits.float(), dim=-1)[:, injection_id].cpu().tolist())
```

**File: `strong_baselines.py:253-254`** — In `train_finetune`
```python
with autocast_context(device):
    loss = model(**inputs, labels=labels).loss.float()
```

**Assessment: CORRECT (non-blocking notes below)**
- Autocast only enabled for CUDA (bf16 not supported on MPS/CPU) ✓
- Logits cast to `.float()` before softmax → avoids bf16 precision issues in softmax ✓
- Loss cast to `.float()` before backward → keeps gradients in fp32, correct for bf16 training (no GradScaler needed; bf16 has same exponent range as fp32) ✓
- Model params remain fp32; optimizer updates fp32 params → standard mixed-precision pattern ✓

**Minor note**: The `autocast_context` returns a context manager, not a decorator. Usage as `with autocast_context(device):` is correct.

---

### 2. `strong_baselines.py` — Seed Plumbing (including Bootstrap RNG)

**File: `strong_baselines.py:24-25`**
```python
DEFAULT_SEED = 13
RNG = np.random.default_rng(DEFAULT_SEED)
```

**File: `strong_baselines.py:404-412`** — In `main()`
```python
global RNG
args = parse_args()
...
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
RNG = np.random.default_rng(args.seed)
```

**File: `strong_baselines.py:47`** — In `boot()` (unchanged logic)
```python
take = np.concatenate([idx[k] for lab in (0, 1) for k in RNG.choice(uniq[lab], len(uniq[lab]))])
```

**Assessment: CORRECT — improvement over HEAD**
- Module-level `RNG` (numpy Generator) is now properly reseeded in `main()` via `RNG = np.random.default_rng(args.seed)` ✓
- Legacy `np.random.seed()`, `random.seed()`, `torch.manual_seed()` all set consistently ✓
- **HEAD bug fixed**: Old code seeded legacy `np.random` but NOT the `RNG` Generator used by `boot()`; now both are seeded ✓
- `DEFAULT_SEED` constant makes default explicit ✓
- Bootstrap CI will now vary with `--seed` (previously always used seed 13 regardless of CLI) ✓

---

### 3. `strong_baselines.py` — LR and Model Defaults

**File: `strong_baselines.py:26`** — Model default changed
```python
# OLD: FINETUNE_BASE = "distilroberta-base"
FINETUNE_BASE = os.environ.get("CHATGPHISH_FINETUNE_BASE", "microsoft/deberta-v3-base")
```

**File: `strong_baselines.py:393`** — New LR argument
```python
parser.add_argument("--lr", type=float, default=2e-5)
```

**File: `strong_baselines.py:213`** — LR now from args
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
```

**Assessment: CORRECT but BEHAVIORAL CHANGE (non-blocking)**
- LR default changed from hardcoded `3e-5` → `2e-5` (configurable via `--lr`) ✓
- Model default changed from `distilroberta-base` → `microsoft/deberta-v3-base` ✓
- **Warning**: The comment says "DeBERTa-v3 diverges (NaN) on Apple MPS" but the new default IS DeBERTa-v3-base. Users on MPS (Apple Silicon) will hit NaN unless they override via `CHATGPHISH_FINETUNE_BASE` or use `--model protectai`. This is a correctness risk for MPS users — consider adding a runtime warning or falling back to distilroberta on MPS automatically.

---

### 4. `llm_judge/score_judge.py` — Argparse/Env Fallback

**File: `llm_judge/score_judge.py:13-20`**
```python
parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, default=None)
parser.add_argument("--out-dir", type=Path, default=Path("out"))
args = parser.parse_args()
data_root = args.data_root or os.environ.get("CHATGPHISH_DATA_ROOT")
if not data_root:
    parser.error("--data-root is required when CHATGPHISH_DATA_ROOT is not set")
out_dir = args.out_dir if args.out_dir.is_absolute() else HERE / args.out_dir
```

**File: `llm_judge/score_judge.py:24`** — Glob uses `out_dir`
```python
for f in sorted(glob.glob(str(out_dir / "b*.json"))):
```

**File: `llm_judge/score_judge.py:52-54`** — Outputs to `out_dir`
```python
json.dump(rep, open(out_dir / "report.json", "w"), indent=2)
pd.DataFrame(...).to_csv(out_dir / "scores.csv", index=False)
```

**Assessment: CORRECT**
- Fallback priority: CLI arg > env var > error ✓
- Relative `--out-dir` resolved against script directory (`HERE`) ✓
- Output paths now use configurable `out_dir` instead of hardcoded `HERE / "out"` ✓
- **Bug fix**: Old print statement had `len(scores & need) if isinstance(scores, set) else ...` — `scores` is a dict, so `set(scores)` (keys) is correct; new code simplifies to `len(set(scores) & need)` ✓

---

### 5. `llm_judge/run_judge.sh` — Bash Correctness

**File: `llm_judge/run_judge.sh`** — Full diff reviewed

**Assessment: CORRECT with one non-blocking concern**

**Non-blocking concern (line 7-8):**
```bash
one(){ b=$1; o="$O/$b.json"; python3 -c "import json,sys;json.load(open(sys.argv[1]))" "$o" 2>/dev/null && exit 0
  cd "$J/jobs/$b" && "$JUDGE_CLI" -p "$(cat "$J/PROMPT.txt")" -m "$JUDGE_MODEL" --skip-onboarding --no-session --permission-mode plan -t --max-turns 10 > "$o" 2> "$O/$b.log"; rm -rf "$J/jobs/$b/.commandcode"; echo "$b $?"; }
```
- The `exit 0` inside the function exits the **subshell** created by `bash -c 'one {}'`, not the parent script. This is correct for "skip already-processed batch" logic.
- **Risk**: If `PROMPT.txt` is missing, `cat` fails silently (empty string), and the judge runs with an empty prompt. Consider adding a check: `[ -f "$J/PROMPT.txt" ] || { echo "PROMPT.txt missing"; exit 1; }`
- **Risk**: `ls "$J/jobs" | xargs -P 5` — if `$J/jobs` doesn't exist, `ls` errors to stderr but `xargs` receives no input (harmless). Could add `ls "$J/jobs" 2>/dev/null` for cleanliness.
- Variable quoting is correct throughout (`"$J"`, `"$O"`, `"$b"`, `"$JUDGE_CLI"`, `"$JUDGE_MODEL"`).
- Exports (`export -f one; export J O JUDGE_CLI JUDGE_MODEL`) are correct for parallel `xargs` subshells.

---

### 6. Metric Computations — Unchanged from HEAD?

**Verified functions with no logic changes:**
- `thr_at_fpr` (line 30-33) — identical
- `tpr_at_test_fpr` (line 36-38) — identical
- `boot` (line 41-49) — identical logic; only `RNG` now reseeded properly
- `cell` (line 52-65) — identical
- `load_sets` (line 284-321) — identical
- `page_scores` / `evaluate_pages` (line 324-378) — identical
- All metric computations in `main()` (lines 459-503) — identical formulas, same thresholds, same bootstrap calls
- `score_judge.py` imports and uses `S.thr_at_fpr`, `S.cell`, `S.boot`, `S.load_sets` — identical metric code path

**Assessment: METRIC COMPUTATIONS UNCHANGED ✓**

---

## Summary

| Area | Status | Notes |
|------|--------|-------|
| bf16 autocast | ✅ Correct | Proper CUDA-only, logits/loss cast to fp32, no GradScaler needed for bf16 |
| Seed plumbing | ✅ Correct (improved) | `RNG` Generator now properly reseeded; legacy + torch seeds all set |
| LR/model defaults | ⚠️ Behavioral change | DeBERTa-v3-base default may NaN on MPS; LR 3e-5 → 2e-5 |
| score_judge argparse/env | ✅ Correct | Clean fallback, relative paths resolved, bug fix in print |
| run_judge.sh bash | ✅ Correct (minor) | `exit 0` in subshell works; consider guard for missing PROMPT.txt |
| Metric computations | ✅ Unchanged | All metric functions and calls identical to HEAD |

**No blocking issues found.** The changes are correct and improve configurability/reproducibility. The only user-facing risk is the DeBERTa-v3-base default on MPS — users should be aware or the code could auto-fallback.
