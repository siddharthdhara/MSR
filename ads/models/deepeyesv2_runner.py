"""DeepEyesV2 (Hong et al., arXiv 2511.05271; github.com/Visual-Agent/DeepEyesV2, Apache-2.0) agentic inference on a single PIL image.
Checkpoint: honglyhly/DeepEyesV2_7B_1031 (the RL model linked from the repo README; Qwen2.5-VL-7B based; the HF card carries no license tag).
The model writes python in <code>```python ...```</code> (zoom/crop/contrast via PIL/matplotlib on `image_1`) or calls search tools, receives the
execution result (+ plt.show() images) and continues until <answer>..</answer>.
Prompts / templates are the official ones (vendor_deepeyesv2/inference_demo.py, unmodified); the loop follows the official inference demo +
the RL env (reinforcement_learning/verl/workers/agent/envs/deepeyesv2/deepeyesv2.py: tool-response turn formatting, '<think>' prefix after tool turns).
Documented deviations from the official pipeline:
 * HF transformers generate (greedy, max_new_tokens=2048/turn, max 10 turns) instead of the vLLM OpenAI server (temperature 0, max_tokens 20480 in the demo).
 * Code sandbox: the official one is an external Jupyter server (ChenShawn/MultiModal-Jupyter-Sandbox, docker/redis, no LICENSE). Here a local
   subprocess with the same contract (persistent namespace, stdout/stderr, plt.show() images; see deepeyesv2_sandbox_worker.py). Execution errors
   are fed back to the model (as in the demo) rather than terminating the episode (as in the RL env).
 * Search tools (text search / image search) need an online search API / Google Lens cache and are NOT available: calls get 'Search error' back
   (n_search_calls records how often the model asked). Irrelevant to this task but a deviation.
"""
from __future__ import annotations
import base64, json, re, subprocess, sys, tempfile, os, time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
sys.path.insert(0, str(Path(__file__).parent / "vendor_deepeyesv2"))
import inference_demo as D  # official, unmodified (imports openai/requests/autopep8 only)

MODEL_ID = "honglyhly/DeepEyesV2_7B_1031"
VIS = "<|vision_start|><|image_pad|><|vision_end|>"
_state = {}

def load():
    if not _state:
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()  # load on CPU first
        for _ in range(500):  # shared GPU: retry the move until memory is available
            try: model.to("cuda:0"); break
            except torch.cuda.OutOfMemoryError:
                model.to("cpu"); torch.cuda.empty_cache(); time.sleep(30)
        else: raise RuntimeError("could not obtain GPU memory for DeepEyesV2")
        _state.update(proc=proc, model=model)
    return _state

class Sandbox:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-I", str(Path(__file__).parent / "deepeyesv2_sandbox_worker.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=tempfile.mkdtemp(prefix="de2sb_"))
    def run(self, code, timeout=200):
        try:
            self.p.stdin.write(json.dumps({"code": code, "timeout": timeout}) + "\n"); self.p.stdin.flush()
            r = json.loads(self.p.stdout.readline())
        except Exception as e:
            return dict(status="error", stdout="", stderr=f"sandbox failure: {e}", images=[])
        imgs = []
        for b in r["images"]:
            try: imgs.append(_resize(Image.open(BytesIO(base64.b64decode(b))).convert("RGB")))
            except Exception: pass
        r["images"] = imgs; return r
    def close(self):
        try: self.p.stdin.close(); self.p.kill()
        except Exception: pass

def _resize(img):  # official RL env maybe_resize_image (min side >= 32, aspect <= 200)
    return D.maybe_resize_image(img)

@dataclass
class DE2Answer:
    answer: str | None
    direct_answer: str | None
    n_turns: int
    n_code_calls: int
    n_search_calls: int
    n_images_returned: int
    codes: list = field(default_factory=list)
    transcript: str = ""
    status_note: str = ""

def _gen(model, proc, prompt, images, max_new_tokens):
    inputs = proc(text=[prompt], images=images or None, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

@torch.inference_mode()
def ask(img: Image.Image, question: str, max_turns: int = 10, max_new_tokens: int = 2048, do_direct: bool = True) -> DE2Answer:
    s = load(); proc, model = s["proc"], s["model"]; img = img.convert("RGB")
    direct = None
    if do_direct:  # matched control: same checkpoint, no agent prompt / tools
        dm = [{"role": "system", "content": "You are a helpful assistant."},
              {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        direct = _gen(model, proc, proc.apply_chat_template(dm, tokenize=False, add_generation_prompt=True), [img], 32).strip()
    msgs = [{"role": "system", "content": D.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": D.USER_PROMPT.format(question=question).replace("<image>\n", "", 1)}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images = [img]; sb = Sandbox(); transcript = ""; codes = []; n_code = n_search = n_img = 0; ans = None; note = ""
    buf = BytesIO(); img.save(buf, format="PNG")
    sb.run(D.INITIALIZATION_CODE_TEMPLATE.format(base64_image=base64.b64encode(buf.getvalue()).decode()))
    try:
        for turn in range(max_turns):
            gen = _gen(model, proc, prompt, images, max_new_tokens); transcript += f"[turn {turn}] {gen}\n---\n"
            a = re.findall(r"<answer>(.*?)</answer>", gen, re.DOTALL)
            if a: ans = a[-1].strip(); break
            prompt += gen + "<|im_end|>\n"
            if "<code>" in gen:
                code = D.extract_python_code(gen)
                if not code: note = "unparseable <code>"; break
                n_code += 1; codes.append(code)
                r = sb.run(D.fix_python_indentation(code)); il = r["images"][:10]; n_img += len(il)
                res = D.RETURN_PROMPT.format(stdout=r["stdout"], stderr=r["stderr"], image=("Images:\n" + "<image>" * len(il)) if il else "").strip()
                images += il; transcript += f"[sandbox status={r['status']}] {res[:600]}\n---\n"
            elif "<tool_call>" in gen:
                n_search += 1; res = "Search error"; transcript += "[search stub] Search error\n---\n"; il = []
            else:
                note = "no code/tool_call/answer"; break
            prompt += "<|im_start|>user\n" + res.replace("<image>", VIS) + "<|im_end|>\n<|im_start|>assistant\n<think>"
        else:
            note = "max_turns"
    finally:
        sb.close()
    return DE2Answer(ans, direct, turn + 1, n_code, n_search, n_img, codes, transcript, note)
