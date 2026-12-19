"""
dump_head.py -- capture ONE real attention head (decode step) from an LLM for the RTL test.

Saves q (last query), K, V (all keys of that layer's KV head) and the attention scale
into an .npz that gen_vectors.py can turn into RTL test vectors.

Example (Qwen2.5-0.5B: head dim 64, 24 layers, 14 query heads):
  python3 python/dump_head.py --model Qwen/Qwen2.5-0.5B --ctx 4096 --layer 12 --head 3 --out qwen_L12_H3.npz
  python3 python/gen_vectors.py --source npz --npz qwen_L12_H3.npz --eps 0.05
  ./run.sh sim
Note: the RTL supports head dimension 64 and up to 8192 keys.
"""
import argparse, math
import numpy as np
import torch
import torch.nn.functional as F

CAP = {}
_orig = F.scaled_dot_product_attention


def grab(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
    i = CAP.setdefault("i", 0); CAP["i"] = i + 1
    if i == CAP["layer"]:
        H, Hkv = query.shape[1], key.shape[1]
        hk = CAP["head"] // (H // Hkv)
        CAP["q"] = query[0, CAP["head"], -1].float().cpu().numpy()
        CAP["K"] = key[0, hk].float().cpu().numpy()
        CAP["V"] = value[0, hk].float().cpu().numpy()
        CAP["scale"] = scale if scale is not None else 1 / math.sqrt(query.shape[-1])
    return _orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                 scale=scale, enable_gqa=enable_gqa, **kw)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--head", type=int, default=3)
    ap.add_argument("--out", default="head.npz")
    a = ap.parse_args()
    assert a.ctx <= 8192, "RTL limit: 8192 keys"
    CAP.update(layer=a.layer, head=a.head)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-103-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :a.ctx]
    F.scaled_dot_product_attention = grab
    with torch.no_grad():
        model(ids)
    F.scaled_dot_product_attention = _orig
    np.savez(a.out, q=CAP["q"], K=CAP["K"], V=CAP["V"], scale=CAP["scale"])
    print(f"saved {a.out}: q{CAP['q'].shape} K{CAP['K'].shape} V{CAP['V'].shape} scale={CAP['scale']:.4f}")


if __name__ == "__main__":
    main()
