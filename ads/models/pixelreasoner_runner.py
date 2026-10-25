"""Pixel Reasoner (Su et al., NeurIPS 2025; github.com/TIGER-AI-Lab/Pixel-Reasoner, MIT) on one PIL image.
Checkpoint TIGER-Lab/PixelReasoner-RL-v1 (Qwen2.5-VL-7B based, RL-trained to call `crop_image_normalized`).
Re-implements the eval-time multi-turn loop of curiosity_driven_rl/openrlhf/trainer/ppo_utils/experience_maker.py
(`_generate_vllm`, is_eval=True) with plain transformers generate instead of vLLM+ray:
  - prompt: Qwen-Agent NousFnCallPrompt system prompt with both tools (crop_image_normalized, select_frames), user =
    [image, question + VCOT guideline] (the official `sys=vcot` eval setting);
  - greedy decoding; a turn that ends with </tool_call> triggers `crop_image_normalized` (padding 0.1, >28px check),
    the crop is resized with smart_resize(min=256*28*28, max=5120*28*28) and fed back as a user turn
    "\\nHere is the cropped image (Image Size: WxH):" + image; execution errors are fed back as "\\nExecution error:\\n<msg>\\n";
  - termination: no trailing </tool_call>, or >3 prior tool calls, or >16 images, or >12k-200 tokens;
  - image pixel bounds as in the official eval command (MIN_PIXELS=401408, MAX_PIXELS=4014080 in the vLLM processor;
    first image pre-resized with min 256*28*28 / max 8000*28*28 as in experience_maker.py).
Deviations: HF generate (sdpa attention, bf16) rather than vLLM; max_new_tokens per turn = 8192 (eval script default maxlen).
Run ONLY in .venv_pixelreasoner."""
from __future__ import annotations
import re, sys, json
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "vendor_pixelreasoner"))
import pr_tools as T
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_agent.llm.fncall_prompts.nous_fncall_prompt import NousFnCallPrompt, Message, ContentItem

MODEL_ID = "TIGER-Lab/PixelReasoner-RL-v1"
MIN_PIXELS, MAX_PIXELS = 401408, 4014080          # official eval command (README)
_state = {}

def load():
    if not _state:
        proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
        ops = dict(crop_image_normalized=T.CropImageNormalized(), select_frames=T.SelectFrames())
        _state.update(proc=proc, model=model, ops=ops, tools=[ops[k].function for k in ["crop_image_normalized", "select_frames"]],
                      pm=NousFnCallPrompt())
    return _state

@dataclass
class PRAnswer:
    answer: str
    n_tool_calls: int
    bboxes: list = field(default_factory=list)
    crop_sizes: list = field(default_factory=list)
    n_tool_errors: int = 0
    final_text: str = ""
    transcript: str = ""

def _boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += (t[j] == "{") - (t[j] == "}"); j += 1
    return t[i + 7:j - 1] if d == 0 else None

@torch.inference_mode()
def ask(img: Image.Image, question: str, max_new_tokens: int = 8192, with_tools: bool = True) -> PRAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    img = T.resize_cropped(img.convert("RGB"), 256 * 28 * 28, 8000 * 28 * 28)   # process_vision_info bounds in experience_maker (eval)
    msgs = [Message(role="system", content=[ContentItem(text="You are a helpful assistant.")]),
            Message(role="user", content=[ContentItem(image="img0"), ContentItem(text=question + (T.VCOT if with_tools else T.NOTOOL))])]
    if with_tools:
        msgs = s["pm"].preprocess_fncall_messages(messages=msgs, functions=s["tools"], lang=None)
    conv = [m.model_dump() for m in msgs]
    for m in conv:   # replace the image placeholder by the PIL image / normalise to HF chat-template schema
        for c in m["content"]:
            if c.get("image"): c["type"], c["image"] = "image", img
            elif c.get("text") is not None: c["type"] = "text"
    images, raw_images = [img], [img]
    n_calls = n_err = 0; bboxes, crops, transcript = [], [], ""
    while True:
        prompt = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], images=images, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True)
        rsp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=False)[0].replace("<|im_end|>", "").replace("<|endoftext|>", "")
        transcript += rsp + "\n---\n"
        n_tok = inputs.input_ids.shape[1] + (out.shape[1] - inputs.input_ids.shape[1])
        require_tool = rsp[-len(T.tool_end) - 10:].endswith(T.tool_end) if len(rsp) > len(T.tool_end) + 10 else rsp.endswith(T.tool_end)
        force_terminate = n_calls > 3 or len(images) > 16 or n_tok > 12 * 1024 - 200
        conv.append(dict(role="assistant", content=[dict(type="text", text=rsp)]))
        if not require_tool or force_terminate or not with_tools:
            break
        n_calls += 1
        try:
            tp = T.parse_last_tool(prompt + rsp)
            name, args = tp["name"], tp["arguments"]
            assert name == "crop_image_normalized", f"Unsupported operation {name}"
            idx = int(args["target_image"]) - 1
            assert 0 <= idx < len(images), f"Execution Error: Incorrect `target_image` argument in `crop_image_normalized` operation. You can only pick an image within [1,{len(images)}]"
            src = raw_images[idx] if idx < len(raw_images) else images[idx]
            crop = s["ops"][name].call(src, args["bbox_2d"])
            crop = T.resize_cropped(crop, 256 * 28 * 28, 5120 * 28 * 28)
            bboxes.append(args["bbox_2d"]); crops.append(list(crop.size))
            conv.append(dict(role="user", content=[dict(type="text", text=f"\nHere is the cropped image (Image Size: {crop.size[0]}x{crop.size[1]}):"), dict(type="image", image=crop)]))
            images.append(crop)
            if len(images) > 16: break
        except Exception as e:
            n_err += 1
            conv.append(dict(role="user", content=[dict(type="text", text=f"\nExecution error:\n{e}\n")]))
    b = _boxed(rsp)
    return PRAnswer(answer=b if b is not None else rsp, n_tool_calls=n_calls, bboxes=bboxes, crop_sizes=crops,
                    n_tool_errors=n_err, final_text=rsp, transcript=transcript)
