"""
e2e_drift.py -- how far does the error travel through the layers?
For each layer, compares the hidden state with CERTA's hardware decisions (certa_hw)
against dense attention, at the scored decode positions.
Reports the relative error  ||h_certa - h_dense|| / ||h_dense||  per layer (median and max).

Put next to e2e_compare.py. Example (about 1/4 of a full certa_hw run with 2 chunks):
  python3 e2e_drift.py --model Qwen/Qwen2.5-0.5B --dataset wikitext --ctx 2048 \
      --chunks 2 --T 32 --eps 0.05 --device cpu
Results are also written to drift_<model>_<dataset>.csv
"""
import argparse
import torch
import torch.nn.functional as F
import e2e_compare as E


def hidden(model, x):
    with torch.no_grad():
        return model(x, output_hidden_states=True).hidden_states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--method", default="certa_hw")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    ids = tok(E.load_text(a.dataset), return_tensors="pt").input_ids[0]
    chunks = [ids[i * a.ctx:(i + 1) * a.ctx] for i in range(a.chunks)]
    F.scaled_dot_product_attention = E.patched_sdpa
    E.STATE.update(T=a.T, eps=a.eps)
    rel = None
    for c in chunks:
        x = c[None].to(dev)
        E.STATE.update(method="exact"); hd = hidden(model, x)
        E.STATE.update(method=a.method); hc = hidden(model, x)
        r = torch.stack([((c_[0, -a.T:] - d_[0, -a.T:]).norm(dim=-1) /
                          d_[0, -a.T:].norm(dim=-1).clamp(min=1e-12)).cpu()
                         for d_, c_ in zip(hd, hc)])          # (layers+1, T)
        rel = r if rel is None else torch.cat([rel, r], 1)
    F.scaled_dot_product_attention = E._orig_sdpa
    out = f"drift_{a.model.split('/')[-1]}_{a.dataset}.csv"
    with open(out, "w") as f:
        f.write("layer,median_rel_err,max_rel_err\n")
        print(f"model={a.model} method={a.method} eps={a.eps} positions={rel.shape[1]}")
        print(f"{'layer':>5} | {'median rel. error':>17} | {'max rel. error':>14}")
        for i in range(rel.shape[0]):
            med, mx = rel[i].median().item(), rel[i].max().item()
            f.write(f"{i},{med:.6e},{mx:.6e}\n")
            print(f"{i:>5} | {med:17.3e} | {mx:14.3e}")
    print("saved", out)


if __name__ == "__main__":
    main()
