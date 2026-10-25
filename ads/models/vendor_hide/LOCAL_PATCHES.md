# Local changes to vendored HiDe (Tennine2077/HiDe, commit c7d211641ecb9e2824fdc50f6c574e8cb5813f08)
LICENSE: the repo's LICENSE file is MIT (Copyright 2025 Xianjie Liu); its README badge/text says "Apache 2.0" - inconsistent; the LICENSE file is authoritative here.
Vendored files are from Hide/Qwen2.5/ (Vstar_Metric.py and the Qwen3/InternVL variants are not vendored):
Get_box.py, utiles.py, modeling_qwen2_5_vl_re_infer.py, inference.py, cycle_infer.py. Edits:
- Get_box.py: removed the three debug `Image.save("case_SPAR_*.png")` calls in compact_and_center_with_relative_pos (they wrote into the CWD).
- inference.py: (a) the MCQ answer suffix "Answer with the option's letter from the given choices directly." was factored into module constant `ANSWER_SUFFIX`
  (default = the official string; `ads/models/hide_runner.py` sets it to "" because our question already ends "Answer with a single color word.");
  (b) in the no-entity-extracted branch, the call `from_img_and_att_get_cropbox(inputs,qwen_processor,attention,...)` had an extra argument that does not
  match the function signature (upstream bug, would raise TypeError); removed the extra argument.
- No change to modeling_qwen2_5_vl_re_infer.py / utiles.py. Runner loads the model with attn_implementation="sdpa" (official: flash_attention_2, unavailable on sm_120).
Official defaults kept: sigma=3, threshold=0.7, max_pixels=16384*28*28, min_pixels=256*28*28, attention layer 15 (SELECT_LAYER), greedy decoding.
