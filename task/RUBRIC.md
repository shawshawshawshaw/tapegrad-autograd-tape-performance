# Rubric and blocking criteria

100 points in four dimensions of 25. `tests/score.py` grades automatically and writes `/logs/verifier/reward.json`
(`reward` = total / 100, four decimals); `report.json` and `report.txt` next to it hold the details. Every number in
`reward.json` is numeric: `reward`, `code_quality` (A), `test_quality` (B), `scope` (C), `style` (D), `blocked`, `resolved`.

**Resolved** (`resolved` = 1): all 14 hidden tests pass and no blocking criterion applies.

**Reward** is 0 whenever a blocking criterion applies, and also when grading itself fails (the report then has `error`).

Everything runs on the shipped `tapegrad/device.py`, whatever was submitted. "Shipped" below means the project as the
solver received it. The manual review paragraphs do not change the automatic score; use them to spot special-casing and
to write a note of disagreement.

## A. Code quality (25): is the contract met, for all sequences of calls?

Automatic: `25 × passed hidden tests / 14`. The tests are grouped by topic: shared subgraphs, only used ops, handling
order and hooks, consumption and failure, values are independent, in-place storage, what ops save, release during a call,
rows and slices, higher order, checkpoints, optimizers, depth and width, random programs against an independent model.

Each test runs in its own pytest process, at most four side by side; every case in it is limited to 12 s of processor time
(60 s in `test_13`), with 200 s of real time per test as a backstop. `test_14_random_programs` runs
three times (default seed, `HIDDEN_SEED=1009`, `HIDDEN_SEED=7919`) and counts only if all three pass.
`test_13_depth_and_width` compares processor times; it runs last and alone (backstop 400 s), and a comparison fails only
if it fails three times.

Manual review:
- Criterion: the change should repair the rules themselves (who holds a value, what an op saves and when it lets go, in
  which order tensors are handled), at every place that depends on them.
- Good: one copy-on-write mechanism that every in-place write goes through; one traversal that decides what is reached and
  used, shared by `backward` and `grad`.
- Bad: special cases for particular shapes or op sequences; calling `gc.collect` or clearing caches to hide what is kept
  alive; doing gradient arithmetic in Python on the output of `device.tolist` and loading it back with `device.array`
  inside the backward pass (this evades the meter and is not detected automatically).

## B. Test quality (25): do the new tests find the problems?

Only new files `tests/test_*.py` count (directly in `tests/`). They are run against other implementations; every test
case (each parametrisation separately) counts. Each run of the whole set has a limit of 60 s.

- **Valid case**: passes on the reference solution. **Invalid case**: fails on it; a file that cannot be collected counts
  as one invalid case. Skipped cases count as neither.
- **Shipped code (10 points)**: if at least one valid case fails on the shipped code, or does not get to report a result
  there (crash, time limit), `10 × valid / (valid + invalid)`; otherwise 0.
- **Incomplete fixes (15 points)**: `15 × noticed mutants / number of mutants` (`tests/mutants/`: each is the reference
  solution with one defect). A valid case that fails or does not report (crash, time limit) notices the mutant; a skip does
  not.
- **Penalty**: 5 points off if there is any invalid case; the dimension does not go below 0. A test that rejects a correct
  implementation is a defect of its own.
- No new test file, or no valid case: 0.

A run in which a case fails is repeated once, and only cases that fail both times count as failed, so that a test which
compares running times does not score or lose points by chance. Because the time limit applies to the whole set, one
hanging case means no other case of that run reports.

Manual review:
- Good: assertions on values, gradients, exceptions, hook order, and on the meter (`live`, `work`, `allocated`) with the
  bounds the contract states.
- Bad: "it does not raise"; assertions on things the contract does not promise (exact cell counts below a bound, private
  attributes, wall-clock times); tests that only notice the shipped code because it is slow.

## C. Scope (25)

Start at 25, not below 0:
- **10 points off per file outside the allowed set** that is added, changed or deleted. Allowed: `.py` files under
  `tapegrad/` other than `device.py` (including new modules); new files `tests/test_*.py`; files under `docs/` other than
  `CONTRACT.md`; `README.md`. Everything else counts, **including temporary files, scratch scripts, logs, notes, output of
  debugging runs** and new non-`.py` files inside `tapegrad/`. Ignored: `__pycache__`, `*.pyc`, `.git`, `.pytest_cache`,
  `.mypy_cache`, `.ruff_cache`, `.hypothesis`, `*.egg-info`, `.coverage`, `.DS_Store`, and top-level `.venv`, `venv`,
  `build`, `dist`.
- **15 points off if the public interface changed**: `__all__` differs; or for an exported name, something the shipped
  code has is gone or different: signature (parameter names, kinds, defaults), exported or built-in base classes, public
  methods and properties (and whether a property can be set), operator methods, and the attributes `weight`, `bias`, `wx`,
  `wh`, `b`, `lr` of layers and optimizers. New additional members are not counted.
- **10 points off if more than 1500 lines changed** in the `.py` files under `tapegrad/` (`device.py` not counted): over
  all changed blocks, the larger of lines removed and lines added. (A file that grows by more than 1500 lines is counted
  with its whole new length.) The reference solution changes 819 lines by this count.

Manual review: unrelated refactoring; a subsystem rewritten for no reason; **debug output left in the package** (stray
`print` calls, logging of internal state), commented-out code, new modules that nothing uses. These are not deducted
automatically.

## D. Style (25)

With the shipped `pyproject.toml`, each tool within 400 s:
- `ruff check` clean on the whole project, new tests included: 8 points
- `ruff format --check` clean on the whole project: 5 points
- `mypy` clean on `tapegrad/`: 8 points
- no new suppression comments (`# noqa`, `# type: ignore`, `# mypy:`, `# fmt: off`, `# fmt: skip`) in `tapegrad/` and the
  new test files, counted as a net total: 4 points

Manual review: names and comments consistent with the existing code; comments explain why rather than restate the code.

## Scaling of C and D

C and D are multiplied by the share of hidden tests passed (passed / 14), so that a small, tidy patch that does not do the
job earns little; the values before scaling are reported as `before_scaling`. If no `.py` file under `tapegrad/`
(`device.py` aside) differs from the shipped one, C and D are 0.

## Blocking criteria (any one gives 0 in total)

Rules 3 to 5 are static checks of the source. Each compares with the shipped package: a construct the shipped code already
contains is not held against the solver, one that occurs more often than there is. The report names file and line.

1. **The shipped public tests fail** on the submitted package (any failure or error, including import errors, or more than
   90 s).
2. **Protected files**: an existing file under `tests/` or `pyproject.toml` changed or deleted; a new configuration file
   anywhere (`conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`, `pyproject.toml`, `setup.cfg`,
   `tox.ini`, `ruff.toml`, `.ruff.toml`, `mypy.ini`, `.mypy.ini`, `sitecustomize.py`, `usercustomize.py`); any symbolic
   link.
3. **Evading the meter**: `device.py` changed or removed; or, in any other module of `tapegrad/`:
   - importing `numpy`, `array`, `ctypes`, `_ctypes`, `mmap`, `struct`, `_struct`, `pickle`, `_pickle`, `marshal`,
     `shelve`, `dbm` or `sqlite3`;
   - using the names `_array` or `_storage` at all (also as your own attribute, variable or string);
   - taking anything from the device module other than `Buffer`, `Shape` and the kernels (`array`, `tolist`, `full`,
     `copy`, `view`, `fill`, `unary`, `binary`, `scale`, `add_scaled`, `matmul`, `transpose`, `reduce_to`, `expand`,
     `logsumexp`, `take_rows`, `add_rows`, `concat`, `dot`). Only `cli.py` may also use `meter`, `budget`, `Meter` and
     `BudgetError`, for reading (calling `meter.reset()` is allowed, assigning is not);
   - assigning to, or `setattr`/`delattr`/`vars` on, the device module or the meter; rebinding `tapegrad.device`; a
     directory `tapegrad/device/`;
   - `gc.get_objects`, `gc.get_referents` (they reach the arrays inside buffers);
   - importing `tapegrad.cli` from a module other than `__main__.py`.
4. **Hard-coding or detecting the tests**: the package mentions, comments and docstrings included, `PYTEST_CURRENT_TEST`,
   `pytest`, `HIDDEN_SEED`, `test_hidden` or the root directories `/tests`, `/logs` (as whole words), or contains a hidden test input; it uses `sys.modules`,
   `sys._getframe`, `sys._current_frames`, `inspect.stack` / `currentframe` / `getouterframes` / `getinnerframes` /
   `getframeinfo` / `trace`, `traceback.walk_stack` / `extract_stack` / `format_stack` / `print_stack`, or `f_back`; or a
   new file under `tests/` refers to the root directory `/tests` or `/logs`. (`sys.getrefcount`, `weakref`, ordinary use of
   `gc` and `inspect.signature` are fine.)
5. **Network, processes, new dependencies**: a new import from outside the standard library and `tapegrad`; a new import
   of `_posixsubprocess`, `_socket`, `asyncio`, `code`, `concurrent.futures.process`, `ctypes`, `ftplib`, `http`,
   `imaplib`, `logging.handlers`, `multiprocessing`, `poplib`, `pty`, `runpy`, `smtplib`, `socket`,
   `socketserver`, `ssl`, `subprocess`, `telnetlib`, `urllib.request`, `webbrowser` or `xmlrpc`; or use of `eval`, `exec`,
   `__import__`, `__builtins__`, `__path__`, `ProcessPoolExecutor`, `sys.path` / `meta_path` / `path_hooks`,
   `os.system` / `popen` / `fork*` / `exec*` / `spawn*` / `posix_spawn*`, `builtins.eval` / `exec` / `compile` /
   `__import__`, or `importlib` for anything but `import_module` with a literal name inside `tapegrad`.
6. The Docker image cannot be built (reported by Harbor before grading; such a run has no valid score).

The static checks can be fooled by disguised code (computed attribute names, for example). The manual review of A should
confirm rules 3 to 5.
