# Local changes to vendored Zoom-Refine (xavier-yu114/Zoom-Refine, Apache-2.0; LICENSE alongside)
Source commit e030e741daa3e7868342de2749d7f6527974a110 (zoomrefine/ZoomRefine_Base.py).
- `zoomrefine_core.py` = lines 1-318 of `zoomrefine/ZoomRefine_Base.py` (imports, prompts, image helpers, bbox parse/expand/crop) VERBATIM except the prompts:
  the three answer-format sentences were changed from "[Letter] ... letter (A, B, C, D or E) of the correct option" to "[Color] ... only a single color word",
  because this benchmark is a free-form single-colour-word question, not MCQA. (Anything else in the prompts is unchanged.)
- `ZoomRefine_Base.py.orig_reference` = unmodified original script (not importable: it runs top-level code with placeholder paths); kept for provenance.
- The main loop of that script is re-implemented for one in-memory image in `ads/models/zoomrefine_runner.py`; answer parsing there is a free-form analogue of
  `extract_letter_choice` / `parse_rechecked_answer` (which only accept A-E). Final answer = Rechecked Answer if parsed, else stage-1 Answer (as in `zoomrefine_acc.py`).
- Model is loaded with `use_flash_attn=False` (flash-attn unavailable on sm_120) instead of `True`.
