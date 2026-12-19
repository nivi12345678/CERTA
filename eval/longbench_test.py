import os
"""
longbench_test.py  --  LongBench (the 6 tasks used in the Quest paper): exact vs CERTA vs Quest.

For each sample: build the official-style prompt, cut the MIDDLE of the context if it is
too long (LongBench rule), read the prompt with EXACT attention (prefill), then generate the
answer with each attention method (decode). First --dense_layers layers stay exact for every
method (Quest paper setting). Score: QA-F1 (5 QA tasks) and ROUGE-L (GovReport).

Data: THUDM/LongBench on Hugging Face (open). With datasets < 4.0 it loads directly.

Run (GPU strongly recommended):
  python3 longbench_test.py --model Qwen/Qwen2.5-1.5B-Instruct --n 20 --max_len 16000
  python3 longbench_test.py --tasks hotpotqa narrativeqa --n 10            # quick try
Needs certified_attention.py, quick_test.py, needle_test.py in the same folder.
"""
import argparse, collections, copy, json, math, re, string, time
import torch
import torch.nn.functional as F
import certified_attention as ca
import needle_test as nt

TASKS = {   # name: (prompt template, max new tokens, metric)
    "narrativeqa": ("You are given a story, which can be either a novel or a movie script, and a question. "
                    "Answer the question as concisely as you can, using a single phrase if possible. "
                    "Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on "
                    "the story as concisely as you can, using a single phrase if possible. Do not provide any "
                    "explanation.\n\nQuestion: {input}\n\nAnswer:", 128, "f1"),
    "qasper": ("You are given a scientific article and a question. Answer the question as concisely as you can, "
               "using a single phrase or sentence if possible. If the question cannot be answered based on the "
               "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
               "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n "
               "Answer the question based on the above article as concisely as you can, using a single phrase or "
               "sentence if possible. If the question cannot be answered based on the information in the article, "
               "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or "
               "\"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:", 128, "f1"),
    "multifieldqa_en": ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following "
                        "question based on the above text, only give me the answer and do not output any other "
                        "words.\n\nQuestion: {input}\nAnswer:", 64, "f1"),
    "hotpotqa": ("Answer the question based on the given passages. Only give me the answer and do not output any "
                 "other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the "
                 "given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\n"
                 "Answer:", 32, "f1"),
    "gov_report": ("You are given a report by a government agency. Write a one-page summary of the report.\n\n"
                   "Report:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:", 512, "rouge"),
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not output any "
                 "other words. The following are some examples.\n\n{context}\n\n{input}", 32, "f1"),
}


# ------------------------------------------------------------------ metrics (LongBench-style)
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred, gold):
    a, b = pred.lower().split(), gold.lower().split()
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def score(pred, answers, metric, task):
    if task == "triviaqa":
        pred = pred.lstrip("\n").split("\n")[0]          # LongBench: first line only
    f = qa_f1 if metric == "f1" else rouge_l
    return max(f(pred, a) for a in answers)


# ------------------------------------------------------------------ decode attention with dense layers
DENSE = {"n": 2}


def lb_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
    layer = DENSE.setdefault("i", 0); DENSE["i"] = layer + 1
    if query.shape[2] > 1 or layer < DENSE["n"]:          # prefill, or first layers -> exact
        return ca._orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                             is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    return nt.method_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)


@torch.no_grad()
def generate(model, cache, last_ids, n_new, tok):
    out = []
    DENSE["i"] = 0
    r = model(last_ids, past_key_values=cache, use_cache=True)
    for _ in range(n_new):
        nxt = r.logits[:, -1].argmax(-1, keepdim=True)
        if nxt.item() == tok.eos_token_id or nxt.item() in getattr(model, "_stop_ids", ()):
            break
        out.append(nxt.item())
        DENSE["i"] = 0
        r = model(nxt, past_key_values=r.past_key_values, use_cache=True)
    return tok.decode(out, skip_special_tokens=True)


def build_ids(tok, task, sample, max_len, device):
    tmpl = TASKS[task][0]
    ctx_ids = tok(sample["context"], add_special_tokens=False).input_ids
    shell = len(tok(tmpl.format(context="", input=sample["input"])).input_ids) + 64
    room = max_len - shell
    if len(ctx_ids) > room:                                    # cut the MIDDLE (LongBench rule)
        half = room // 2
        ctx = tok.decode(ctx_ids[:half], skip_special_tokens=True) + tok.decode(ctx_ids[-half:], skip_special_tokens=True)
    else:
        ctx = sample["context"]
    prompt = tmpl.format(context=ctx, input=sample["input"])
    if task in ("triviaqa",) or not getattr(tok, "chat_template", None):
        ids = tok(prompt, return_tensors="pt").input_ids        # few-shot task: no chat template
    else:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt")
    return ids.to(device)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--n", type=int, default=20, help="samples per task")
    ap.add_argument("--max_len", type=int, default=16000, help="max prompt tokens (middle is cut)")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--quest", type=float, nargs="+", default=[0.25, 0.10])
    ap.add_argument("--dense_layers", type=int, default=2)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                    help="model weights; auto = bfloat16 on GPU (half the memory), float32 on CPU")
    a = ap.parse_args()
    DENSE["n"] = a.dense_layers
    nt.M.update(bound="plane8", cert="tight2", B=a.block)
    ca.CFG.update(mass="perkey", vbits=8)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    dt = a.dtype if a.dtype != "auto" else ("bfloat16" if dev == "cuda" else "float32")
    print(f"device={dev}  weights={dt}  max_len={a.max_len}")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, dt),
                                                 attn_implementation="sdpa").to(dev).eval()
    stop = [t for t in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
            if isinstance(t, int) and t >= 0]
    model._stop_ids = tuple(stop)
    F.scaled_dot_product_attention = lb_sdpa

    methods = ["exact"] + [f"certa{e}" for e in a.eps] + [f"quest{int(r * 100)}" for r in a.quest]
    out_json = f"longbench_{a.model.replace('/', '_')}.json"
    table = {}
    if os.path.exists(out_json):            # keep tasks finished in earlier runs
        table = json.load(open(out_json)).get("results", {})
        print("loaded earlier results for:", ", ".join(table) or "none")
    for task in a.tasks:
        ds = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        n = min(a.n, len(ds))
        sums = {m: 0.0 for m in methods}
        kept = {m: [0.0, 0.0] for m in methods}
        t0 = time.time()
        for i in range(n):
            s = ds[i]
            ids = build_ids(tok, task, s, a.max_len, dev)
            nt.M["name"] = "exact"; DENSE["i"] = 0
            with torch.no_grad():
                # only the KV cache is needed from prefill: skip the huge
                # 16K x 150K-word logits table (that is what ran out of memory)
                try:
                    pre = model(ids[:, :-1], use_cache=True, logits_to_keep=1)
                except TypeError:
                    pre = model(ids[:, :-1], use_cache=True, num_logits_to_keep=1)
            for m in methods:
                for k_ in nt.LOG: nt.LOG[k_] = 0.0
                if m == "exact":
                    nt.M["name"] = "exact"
                elif m.startswith("certa"):
                    nt.M.update(name="certa", eps=float(m[5:]))
                else:
                    nt.M.update(name="quest", rho=int(m[5:]) / 100)
                pred = generate(model, copy.deepcopy(pre.past_key_values), ids[:, -1:], TASKS[task][1], tok)
                sums[m] += score(pred, s["answers"], TASKS[task][2], task)
                kept[m][0] += nt.LOG["read"]; kept[m][1] += nt.LOG["dense"]
            del pre
            if dev == "cuda": torch.cuda.empty_cache()
            print(f"  {task} {i + 1}/{n}  ({time.time() - t0:.0f}s)  " +
                  "  ".join(f"{m}={100 * sums[m] / (i + 1):.1f}" for m in methods), flush=True)
        table[task] = {m: {"score": 100 * sums[m] / n,
                           "kv_read_pct": (100 * kept[m][0] / kept[m][1]) if kept[m][1] else 100.0}
                       for m in methods}
        json.dump({"args": vars(a), "results": table}, open(out_json, "w"), indent=2)

    print("\n=== LongBench scores (higher is better; KV read % of dense in brackets, decode only) ===")
    print(f"{'task':16s} " + " ".join(f"{m:>16s}" for m in methods))
    methods = [m for m in methods if all(m in table[t] for t in table)]
    for task, r in table.items():
        print(f"{task:16s} " + " ".join(f"{r[m]['score']:7.1f} ({r[m]['kv_read_pct']:5.1f}%)" for m in methods))
    avg = {m: sum(table[t][m]["score"] for t in table) / len(table) for m in methods}
    print(f"{'AVERAGE':16s} " + " ".join(f"{avg[m]:7.1f}{'':9s}" for m in methods))


if __name__ == "__main__":
    main()
