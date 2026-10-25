"""DyFo (Li et al., CVPR 2025; github.com/PKU-ICST-MIPL/DyFo_CVPR2025 @debce29, Apache-2.0) on a single PIL image, Qwen2-VL-7B-Instruct path.
Training-free MCTS visual search: LMM (Qwen/Qwen2-VL-7B-Instruct) <-> visual expert (Lang-SAM = GroundingDINO-base + SAM2.1-small,
luca-medeiros/lang-segment-anything @918043e, Apache-2.0, vendored in vendor_dyfo/lang_sam_pkg). The official class
`MCTSQuestionSample` (dyfo/src/policies/vstar/MCTS.py, vendored unmodified) is subclassed here; only the two I/O methods are replaced:
  * generate(): the official code calls a vLLM OpenAI server; we run the same Qwen2-VL-7B-Instruct checkpoint in-process with HF generate (greedy).
  * get_expert_boxes(): the official code POSTs to expert_server/model_service.py (LangSAM.predict, box_threshold=0.3, text_threshold=0.25);
    we call the same LangSAM.predict in-process (boxes are returned exactly as in the server).
  * get_final_answer(): the official one is multiple-choice (option letters A-D, weighted voting over all tree nodes' answers by leaf reward,
    fallback = answer on the original image if all weights are 0). Our benchmark is open-ended ('single color word'), so the same procedure is
    kept but votes are over the normalised answer strings and no option list/letter instruction is appended. This is the one algorithmic deviation.
MCTS hyper-parameters are the official ones (depth 4, 12 simulations, c_puct 1.0, ensemble on). The MCTS uses python `random`; seeded per call.
Runs in .venv_dyfo (torch 2.7.1+cu128, transformers 4.55.0). See vendor_dyfo/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import asyncio, base64, io, random, re, sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_dyfo"
sys.path.insert(0, str(VEND / "src")); sys.path.insert(0, str(VEND / "lang_sam_pkg"))
MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
_s = {}

def load():
    if not _s:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        from lang_sam import LangSAM
        _s["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _s["model"] = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        _s["expert"] = LangSAM()
        from policies.vstar.MCTS import MCTSQuestionSample
        _s["cls"] = _make_cls(MCTSQuestionSample)
    return _s

def _b64_to_pil(b): return Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")

def _make_cls(Base):
    class DyFoSample(Base):
        def __init__(self, row, args, round_idx=0):
            super().__init__(row, args, round_idx)
            self.log = {"expert_calls": 0, "lmm_calls": 0}

        @torch.inference_mode()
        async def generate(self, prompt, image, max_tokens=1024):
            proc, model = _s["proc"], _s["model"]
            img = _b64_to_pil(image)
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
            out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            self.log["lmm_calls"] += 1
            return proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

        @torch.inference_mode()
        async def get_expert_boxes(self, image, text):
            self.log["expert_calls"] += 1
            try:
                r = _s["expert"].predict(images_pil=[_b64_to_pil(image)], texts_prompt=[text], box_threshold=0.3, text_threshold=0.25)[0]
            except Exception as e:  # official server returns HTTP 500 -> client returns None; keep that behaviour but make it visible
                self.log["expert_errors"] = self.log.get("expert_errors", 0) + 1; self.log["expert_last_error"] = f"{type(e).__name__}: {e}"
                return None
            return {"boxes": r["boxes"].tolist() if len(r["boxes"]) else [], "labels": list(r["labels"]) if len(r["labels"]) else [], "masks": []}

        async def get_final_answer(self):
            initial_state = {'depth': 0, 'image': self.image, 'action_history': [], 'text': self.row['question'],
                             'image_width': self.image_width, 'image_height': self.image_height,
                             'region_coords': (0, 0, self.image_width, self.image_height)}
            for _ in range(self.n_simulations):
                await self.single_run(initial_state)
            all_nodes, stack = [], [self.root]
            while stack:
                n = stack.pop(); all_nodes.append(n); stack.extend(n.children.values())
            final_qs = self.row['question']
            answers = []
            for n in all_nodes:
                a = (await self.generate(final_qs, n.state['image'])).strip()
                answers.append((a, n.leaf_reward, n))
            vote = defaultdict(float)
            for a, w, _ in answers:
                vote[re.sub(r"[^a-z ]", "", a.lower()).strip()] += w
            if all(w == 0 for w in vote.values()):
                fa = (await self.generate(final_qs, self.image)).strip(); mode = "fallback_original_image"
            else:
                fa = max(vote, key=vote.get); mode = "weighted_vote"
            self.log.update(n_nodes=len(all_nodes), vote=dict(vote), mode=mode,
                            node_answers=[(a, round(w, 3), list(map(float, n.state['region_coords']))) for a, w, n in answers])
            return fa

        async def _process(self):
            self.key_objects = await self.extract_key_objects()
            self.log["key_objects"] = self.key_objects
            fa = await self.get_final_answer()
            return fa
    return DyFoSample

@dataclass
class DyFoAnswer:
    answer: str
    direct_answer: str
    info: dict = field(default_factory=dict)

def ask(pil_image: Image.Image, question: str, seed: int = 42) -> DyFoAnswer:
    s = load()
    buf = io.BytesIO(); pil_image.convert("RGB").save(buf, format="PNG")
    row = {"image": base64.b64encode(buf.getvalue()).decode(), "question": question, "hint": None, "A": None, "B": None, "C": None, "D": None,
           "index": 0, "answer": ""}
    args = type("A", (), dict(model_path=MODEL_ID, image_size=5000, temperature=0, single_pred_prompt=True, lang="en"))()
    random.seed(seed)
    samp = s["cls"](row, args)
    async def go():
        ans = await samp._process()
        direct = (await samp.generate(question, row["image"])).strip()
        return ans, direct
    ans, direct = asyncio.run(go())
    return DyFoAnswer(ans, direct, samp.log)
