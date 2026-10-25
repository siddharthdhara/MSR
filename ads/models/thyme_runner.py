"""Thyme (Zhang et al., ICLR 2026, arXiv 2508.11630; github.com/yfzhang114/Thyme, Apache-2.0) on one PIL image.
Checkpoint: Kwai-Keye/Thyme-RL (Qwen2.5-VL-7B based; writes Python code for crop/zoom/contrast that is executed in the repo sandbox).
Run ONLY in .venv_thyme. Loop = official eval/inference.py -> eval/utils.py::run_evaluation (vendored prompts/constants in
vendor_thyme/eval_utils.py, sandbox in vendor_thyme/sandbox.py), re-implemented here to return a structured trace:
greedy generate with stop_strings ["</code>","</answer>"], MAX_ITERATIONS=5, 2048 new tokens/step, sdpa attention, bf16; the image is
passed by file path (the sandbox code opens `image_path`) with the repo's "### User Image Path / Size" prompt suffix.
Safety (the model writes code that we execute): (1) repo static filter check_dangerous_code + restricted builtins + 10 s per-call timeout
(vendored, unchanged); (2) ADDED by us at runtime: `open` inside the sandbox is replaced by a guard that refuses write modes outside the
per-call temp dir; process cwd is that temp dir; image + outputs live only in the temp dir; (3) ADDED: socket.connect/connect_ex/getaddrinfo
patched to raise after model load and HF_HUB_OFFLINE=1 (no namespace/unshare privileges are available here for a real network jail).
Residual caveat: the repo sandbox also exposes `os`/`shutil` objects (its regex filter blocks remove/rename/rmtree/move/subprocess/sys/eval/exec).
Official behaviour kept: a failed code execution `continue`s the loop without recording a step (greedy => the same output may repeat).
`direct_answer` (matched control, same checkpoint): plain chat, no sandbox system prompt, question only, greedy.
"""
from __future__ import annotations
import builtins, copy, os, re, socket, sys, tempfile, shutil
from dataclasses import dataclass, field
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor_thyme"))
import sandbox as SB
import eval_utils as EU
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Kwai-Keye/Thyme-RL"
_s: dict = {}

def load():
    if not _s:
        _s["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _s["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
        def _deny(*a, **k): raise OSError("network disabled")
        socket.socket.connect = _deny; socket.socket.connect_ex = _deny; socket.getaddrinfo = _deny
    return _s

_real_open = builtins.open
_ROOT = {"dir": None}
def _guarded_open(file, mode="r", *a, **k):
    if any(c in mode for c in "wax+"):
        p = os.path.realpath(os.fspath(file))
        if not (_ROOT["dir"] and p.startswith(_ROOT["dir"] + os.sep)):
            raise PermissionError(f"sandbox write outside temp dir denied: {file}")
    return _real_open(file, mode, *a, **k)
SB.open = _guarded_open  # module global shadows the builtin inside _sandboxed_execution_target

@dataclass
class ThAnswer:
    answer: str
    answer_found: bool
    n_code_calls: int          # code blocks emitted
    n_code_ok: int             # executed with a returned image/result
    codes: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    n_iterations: int = 0
    direct_answer: str = ""
    out_images: list = field(default_factory=list)   # PIL (not serialised)

@torch.inference_mode()
def ask(img: Image.Image, question: str, with_direct: bool = True) -> ThAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="thyme_")); _ROOT["dir"] = tmp
    cwd = os.getcwd(); os.chdir(tmp)
    r = ThAnswer("", False, 0, 0)
    try:
        in_path = os.path.join(tmp, "input.png"); img.convert("RGB").save(in_path)
        out_dir = os.path.join(tmp, "out")
        hist = [{"role": "system", "content": [{"type": "text", "text": EU.SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": in_path},
                                             {"type": "text", "text": EU.generate_prompt_final_qa(question, in_path)}]}]
        code_re = re.compile(r"<code>\s*(?:```\s*)?(?:python\s*)?([\s\S]*?)\s*(?:```\s*)?</code>", re.IGNORECASE)
        ctx = {}
        for it in range(EU.MAX_ITERATIONS):
            r.n_iterations = it + 1
            text = proc.apply_chat_template(hist, tokenize=False, add_generation_prompt=(it == 0))
            if it != 0 and text.endswith("<|im_end|>\n"): text = text[:-len("<|im_end|>\n")]
            imgs, vids = process_vision_info(hist)
            inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to(model.device)
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=EU.MAX_NEW_TOKENS_PER_STEP,
                                 eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.eos_token_id,
                                 stop_strings=EU.SPECIAL_STRING_LIST, tokenizer=proc.tokenizer, temperature=None, top_p=None, top_k=None)
            seg = proc.decode(gen[0, inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            r.segments.append(seg)
            content = []
            if "</answer>" in seg: content.append({"type": "text", "text": seg})
            m = code_re.search(seg)
            if m:
                code = m.group(1).strip(); r.n_code_calls += 1; r.codes.append(code)
                paths, out, err, new_ctx = SB.execute_code_in_sandbox(code, in_path, temp_output_dir=out_dir, previous_execution_context=ctx)
                if not paths:
                    r.errors.append(str(err)); continue
                content += [{"type": "text", "text": seg}, {"type": "text", "text": "<sandbox_output>"}]
                has_img = False
                if os.path.exists(paths[0]):
                    for p in paths:
                        if os.path.exists(p):
                            has_img = True; content.append({"type": "image", "image": p})
                            try: r.out_images.append(Image.open(p).convert("RGB").copy())
                            except Exception: pass
                else:
                    content.append({"type": "text", "text": paths[0]})
                if has_img or not os.path.exists(paths[0]):
                    content.append({"type": "text", "text": "</sandbox_output>"}); r.n_code_ok += 1
                    ctx = new_ctx or ctx
                else:
                    r.errors.append("no valid output image"); continue
            elif "</answer>" not in seg:
                break
            if hist[-1]["role"] == "user": hist.append({"role": "assistant", "content": content})
            else: hist[-1]["content"] += content
            if "</answer>" in seg: break
            if int(gen[0][-1]) == proc.tokenizer.eos_token_id: break
        full = "".join(c["text"] for mm in hist if mm["role"] == "assistant" for c in mm["content"] if c["type"] == "text")
        a = re.search(r"<answer>(.*?)</answer>", full, re.DOTALL)
        if a: r.answer, r.answer_found = a.group(1).strip(), True
        if with_direct:
            t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": in_path}, {"type": "text", "text": question}]}],
                                         tokenize=False, add_generation_prompt=True)
            im2, _ = process_vision_info([{"role": "user", "content": [{"type": "image", "image": in_path}]}])
            inp = proc(text=[t], images=im2, padding=True, return_tensors="pt").to(model.device)
            g = model.generate(**inp, do_sample=False, max_new_tokens=64, temperature=None, top_p=None, top_k=None)
            r.direct_answer = proc.decode(g[0, inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
    finally:
        os.chdir(cwd); _ROOT["dir"] = None; shutil.rmtree(tmp, ignore_errors=True)
    return r
