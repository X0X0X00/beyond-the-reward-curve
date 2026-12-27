"""Sampling probe of a policy checkpoint: response lengths only (no text is kept).

    python probe06.py --ckpt <.../ckpt/global_step_N/actor/huggingface> --tokenizer <base model dir> --data <val.parquet>
                      --n 10 --max-tokens 4096 --seed 1 --out <lengths.json> [--rows <rows.json>]

Every prompt of the table, or the rows listed in --rows (chat template as in training), gets n sampled responses with the training decoding: temperature 1,
top_p 1, top_k off, stop at <|endoftext|> or <|im_end|>. Output: per prompt the n response lengths in tokens and whether each
hit the limit, plus summary statistics (mean, share at the limit, between-prompt share of variance rho over the first 8 draws,
and the distribution over prompts of the 8th shortest of 10 draws, which decides when Tail's short round completes a prompt).
"""
import argparse, json, time

import numpy as np


def icc(L):
    n = L.shape[1]
    msb = n * L.mean(1).var(ddof=1)
    msw = L.var(axis=1, ddof=1).mean()
    return float(max(0.0, (msb - msw) / (msb + (n - 1) * msw)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ckpt", "--tokenizer", "--data", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", default=None, help="JSON list of row indices of --data to use (default: all rows)")
    ap.add_argument("--greedy", action="store_true", help="one greedy answer per prompt, as in validation")
    ap.add_argument("--reward", default=None, help="path of reward_math_verify.py: score every response (+1/-1), text is not kept")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = pq.read_table(a.data, columns=["prompt", "reward_model"]).to_pylist()
    idx = json.load(open(a.rows)) if a.rows else list(range(len(rows)))
    rows = [rows[i] for i in idx]
    ids = [list(tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True, return_dict=False)) for r in rows]
    rm = None
    if a.reward:
        # Import under the real module name with its folder on sys.path: the reward's spawn pool pickles _verify by reference,
        # which fails for a module loaded from a spec and not in sys.modules (every score then silently became -1; fixed 12/22).
        # Self-test before generation; if it fails, lengths are still produced and scores are left out.
        import importlib, os, sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.reward)))
        rm = importlib.import_module("reward_math_verify")
        ok = [rm.compute_score_pm1(solution_str=f"The answer is $\\boxed{{{g}}}$.", ground_truth=g)["score"] for g in ("2", "1/2")]
        bad = rm.compute_score_pm1(solution_str="The answer is $\\boxed{3}$.", ground_truth="2")["score"]
        if not (ok == [1.0, 1.0] and bad == -1.0):
            print(f"WARNING reward self-test failed ({ok}, {bad}): scores left out", flush=True)
            rm = None
    t0 = time.time()
    llm = LLM(model=a.ckpt, tokenizer=a.tokenizer, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=0.7, max_model_len=8192,
              max_num_seqs=256, enable_prefix_caching=True)
    if a.greedy:
        a.n = 1
    sp = SamplingParams(n=a.n, temperature=0.0 if a.greedy else 1.0, top_p=1.0, top_k=-1, max_tokens=a.max_tokens, seed=a.seed,
                        stop_token_ids=[151643, 151645], repetition_penalty=1.0)
    outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids], sp)
    L = np.array([[len(c.token_ids) for c in o.outputs] for o in outs])
    cut = np.array([[c.finish_reason == "length" for c in o.outputs] for o in outs])
    eighth = np.sort(L, axis=1)[:, 7] if a.n >= 8 else None
    score = None
    if rm is not None:
        score = np.array([[float(rm.compute_score_pm1(solution_str=c.text, ground_truth=r["reward_model"]["ground_truth"])["score"])
                           for c in o.outputs] for o, r in zip(outs, rows)])
    s = dict(ckpt=a.ckpt, n=a.n, max_tokens=a.max_tokens, seed=a.seed, prompts=int(L.shape[0]), gen_s=time.time() - t0,
             mean=float(L.mean()), median=float(np.median(L)), p90=float(np.percentile(L, 90)), at_limit=float(cut.mean()),
             rho8=icc(L[:, :8].astype(float)) if a.n >= 8 else None, prompts_with_any_cut=float(cut.any(1).mean()), greedy=a.greedy)
    if score is not None:
        s.update(mean_score=float(score.mean()), acc=float((score > 0).mean()))
    if eighth is not None:
        s.update(eighth_of_n_mean=float(eighth.mean()), eighth_of_n_p80=float(np.percentile(eighth, 80)),
                 eighth_of_n_at_limit=float((eighth >= a.max_tokens).mean()))
    json.dump(dict(summary=s, rows=idx, lengths=L.tolist(), cut=cut.astype(int).tolist(),
                   score=None if score is None else score.astype(int).tolist()), open(a.out, "w"))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
