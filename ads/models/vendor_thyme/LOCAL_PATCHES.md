# Thyme vendored source (Apache-2.0; LICENSE kept alongside)
Upstream: https://github.com/yfzhang114/Thyme @ bcf036f206d6c0ba2c25a5083475de9208132bc7 (fetched 2026-10-25)
- `sandbox.py` = swift/trainers/sandbox.py, verbatim (the sandbox used by the official eval/inference.py path; static dangerous-pattern filter,
  restricted builtins, 10 s SIGALRM timeout via timeout_decorator). No edits.
- `eval_utils.py` = eval/utils.py. ONE edit: `from swift.trainers.sandbox import ...` -> `from sandbox import ...` (avoid importing the whole ms-swift package).
  `run_evaluation()` in this file is not called; ads/models/thyme_runner.py re-implements its loop to return structured traces (same prompts/constants).
Extra hardening is applied at runtime in thyme_runner.py (not in vendored files): see its docstring.
