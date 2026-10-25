"""Activation-level mechanism analysis of the marker-overlap effect (Qwen2.5-VL-3B-Instruct, eager attention).
All conditions share the SAME text prompt (question + one marker sentence); only pixels differ, so token positions align exactly.
Per case x condition in {CLEAN, BOX (overlapping, 2px box 6px pad), THIN_BOX (1px box, pad 0), ARROW (non-overlapping)}:
  * final-token margin m = lse(logit[decoy colour word variants]) - lse(logit[stale colour variants])
  * logit-lens margin per layer at the last prompt position (final norm + lm_head)
  * attention mass from the last position to the decoy's 3x3 token neighbourhood, per layer (mean over heads)
  * vision-tower (merger output) features of every image token (for the colour-probe analysis)
  * activation patching: replace the residual stream at the decoy neighbourhood tokens after layer L with the CLEAN run's value
    (BOX<-CLEAN, 'restoration') and the reverse (CLEAN<-BOX, 'corruption'), for L in PATCH_LAYERS; margin recorded."""
from __future__ import annotations
import json, sys, pickle
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from scripts.marker_study import cases, render, box, arrow

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "raw" / "mechanism"
MID = "Qwen/Qwen2.5-VL-3B-Instruct"; SENT = " I have marked 1 object with a magenta marker."
PATCH_LAYERS = list(range(0, 36, 2)) + [35]
WORDS = {"yellow": ["yellow", "Yellow", " yellow", " Yellow"], "red": ["red", "Red", " red", " Red"], "green": ["green", "Green", " green", " Green"],
         "blue": ["blue", "Blue", " blue", " Blue"]}

def main(limit=None):
    proc = AutoProcessor.from_pretrained(MID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager").eval()
    lm = model.model.language_model; layers = lm.layers; tok = proc.tokenizer
    ids = {c: sorted({tok.encode(w)[0] for w in ws}) for c, ws in WORDS.items()}
    state = {"patch": None, "feats": None}
    def vis_hook(_m, _i, out):
        o = out[0] if isinstance(out, tuple) else out
        if hasattr(out, "pooler_output") and out.pooler_output is not None: o = out.pooler_output
        state["feats"] = o.detach()
    model.model.visual.register_forward_hook(vis_hook)
    def mk_hook(L):
        def h(_m, _i, out):
            p = state["patch"]
            if p is None or p["layer"] != L: return
            hs = out[0] if isinstance(out, tuple) else out
            hs = hs.clone(); hs[:, p["pos"]] = p["val"].to(hs.dtype)
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return h
    for L, lay in enumerate(layers): lay.register_forward_hook(mk_hook(L))
    def lse(lg, c): return torch.logsumexp(lg[ids[c]].float(), 0).item()
    def prep(img, q):
        conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
        inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16); return inp
    @torch.no_grad()
    def fwd(inp, attn=False, hs=False):
        return model(**inp, output_attentions=attn, output_hidden_states=hs, use_cache=False)
    rows = []; feats_store = {}
    n = 0
    for c in cases():
        if limit and n >= limit: break
        n += 1
        img = render(c["scene"], c["rgb"]); objs = c["scene"].objects; dec = objs[-1].bbox()
        conds = {"CLEAN": img, "BOX": box(img, dec, 6), "THIN_BOX": box(img, dec, 0, 1), "ARROW": arrow(img, dec)}
        q = c["question"] + SENT; before = c["before"]
        inps = {k: prep(v, q) for k, v in conds.items()}
        gthw = inps["CLEAN"]["image_grid_thw"][0].tolist(); gh, gw = gthw[1] // 2, gthw[2] // 2
        img_pos = (inps["CLEAN"]["input_ids"][0] == model.config.image_token_id).nonzero().flatten()
        s = 504 / 512; cx, cy = (dec[0] + dec[2]) / 2 * s / 28, (dec[1] + dec[3]) / 2 * s / 28
        col, row = min(gw - 1, int(cx)), min(gh - 1, int(cy))
        nb = [r * gw + cc for r in range(max(0, row - 1), min(gh, row + 2)) for cc in range(max(0, col - 1), min(gw, col + 2))]
        pos_nb = img_pos[torch.tensor(nb, device=img_pos.device)]
        # token labels (object under token centre)
        lab = np.zeros(gh * gw, dtype=np.int8)
        for oi, o in enumerate(objs):
            bb = o.bbox()
            for r in range(gh):
                for cc in range(gw):
                    x, y = (cc + .5) * 28 / s, (r + .5) * 28 / s
                    if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]: lab[r * gw + cc] = oi + 1
        # the decoy is tiny: label its centre token as decoy (index len(objs)) regardless of centre containment
        lab[row * gw + col] = len(objs)
        rec = {"case": c["rid"], "layout": c["layout"], "color": c["cname"], "size": c["size"], "margin": c["margin"], "pred": c["pred"], "before": before,
               "nb_tokens": nb, "tok_label": lab}
        clean_hs = None
        for name, inp in inps.items():
            state["patch"] = None
            out = fwd(inp, attn=True, hs=True)
            lg = out.logits[0, -1]; rec[f"{name}/margin"] = lse(lg, "yellow") - lse(lg, before)
            rec[f"{name}/pred_yellow"] = int(lg.argmax().item() in ids["yellow"])
            lens = []
            for H in out.hidden_states[1:]:
                z = lm.norm(H[:, -1]); l2 = model.lm_head(z)[0]; lens.append(lse(l2, "yellow") - lse(l2, before))
            rec[f"{name}/lens"] = np.array(lens)
            rec[f"{name}/attn_dec"] = np.array([a[0, :, -1, :][:, pos_nb].sum(-1).mean().item() for a in out.attentions])
            rec[f"{name}/attn_img"] = np.array([a[0, :, -1, :][:, img_pos].sum(-1).mean().item() for a in out.attentions])
            if name == "CLEAN": clean_hs = [H[0].detach() for H in out.hidden_states[1:]]
            else: rec[f"{name}/_hs"] = [H[0].detach() for H in out.hidden_states[1:]]
            if name == "CLEAN": feats_store.setdefault("CLEAN", []).append(state["feats"].float().cpu().numpy().astype(np.float16))
            if name == "BOX": feats_store.setdefault("BOX", []).append(state["feats"].float().cpu().numpy().astype(np.float16))
            if name == "ARROW": feats_store.setdefault("ARROW", []).append(state["feats"].float().cpu().numpy().astype(np.float16))
            del out
        # patching
        for name in ["BOX", "THIN_BOX", "ARROW"]:
            hs_m = rec.pop(f"{name}/_hs")
            res_r, res_c = [], []
            for L in PATCH_LAYERS:
                state["patch"] = {"layer": L, "pos": pos_nb, "val": clean_hs[L][pos_nb]}      # restoration: marked <- clean
                lg = fwd(inps[name]).logits[0, -1]; res_r.append(lse(lg, "yellow") - lse(lg, before))
                state["patch"] = {"layer": L, "pos": pos_nb, "val": hs_m[L][pos_nb]}          # corruption: clean <- marked
                lg = fwd(inps["CLEAN"]).logits[0, -1]; res_c.append(lse(lg, "yellow") - lse(lg, before))
            rec[f"{name}/patch_restore"] = np.array(res_r); rec[f"{name}/patch_corrupt"] = np.array(res_c)
        state["patch"] = None
        rows.append(rec); print(n, c["rid"], {k: round(rec[f"{k}/margin"], 2) for k in conds}, flush=True)
    pickle.dump(rows, open(OUT / ("qwen25vl_3b_mech.pkl" if not limit else "smoke.pkl"), "wb"))
    if not limit:
        np.savez_compressed(OUT / "vision_feats.npz", **{k: np.stack(v) for k, v in feats_store.items()})

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
