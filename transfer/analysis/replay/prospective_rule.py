"""Frozen prospective rule of PREREG_1222.md amendment 3, for one seed's new 0.6B/4K Sync-Tail pair.
Reads ONLY metric rows with step <= 20 and the validation dumps of updates 10 and 20; prints aggregates (no text).
Usage on the cluster: <venv python> -I prospective_rule.py <sync run dir .../GRPO/<name>> <tail run dir> <tokenizer dir>
"""
import glob, hashlib, json, sys
from statistics import median

T, AT, KT = "timing_s/step", "tokens/attempted_response", "tokens/accepted_response"


def rows(run):
    out, h = {}, hashlib.sha256()
    for p in sorted(glob.glob(run + "/metrics.*.jsonl")):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            s = r.get("step")
            if not isinstance(s, int) or s > 20:
                continue  # updates after 20 are never read into the rule
            d = r.get("data", r)
            if T in d:
                out[s] = d
    for s in sorted(out):
        h.update(json.dumps([s, out[s].get(T), out[s].get("timing_s/save_checkpoint", 0), out[s].get(AT), out[s].get(KT)]).encode())
    return out, h.hexdigest()


def filt(run):  # sensitivity only: the stalled-update filter the backtest used
    w = [d.get("timing_s/update_weights", 0.0) for d in run.values()]
    lim = max(10.0, 5 * median(w))
    return {k: d for k, d in run.items() if d.get("timing_s/update_weights", 0.0) <= lim}


def m(run, q, lo, hi):
    x = [run[i][q] - (run[i].get("timing_s/save_checkpoint", 0) if q == T else 0) for i in range(lo, hi + 1) if i in run and q in run[i]]
    return sum(x) / len(x), len(x)


def vlen(run, step, tok):
    p = f"{run}/val_generations/{step}.jsonl"
    n = [len(tok(json.loads(l)["output"], add_special_tokens=False)["input_ids"]) for l in open(p)]
    return sum(n) / len(n), len(n), hashlib.sha256(open(p, "rb").read()).hexdigest()


def rule(S, Tl, tok_v):
    def rt(q, lo, hi):
        a, na = m(Tl, q, lo, hi); b, nb = m(S, q, lo, hi)
        return a / b, na, nb
    rtB = rt(T, 11, 20); raA, raB = rt(AT, 1, 10), rt(AT, 11, 20); rkA, rkB = rt(KT, 1, 10), rt(KT, 11, 20)
    terms = [raB[0] / raA[0], rkB[0] / rkA[0]]
    out = dict(R_t_B=rtB, R_t_A=rt(T, 1, 10), R_a_A=raA, R_a_B=raB, R_k_A=rkA, R_k_B=rkB)
    if tok_v is not None:
        rv10 = tok_v["tail"][10][0] / tok_v["sync"][10][0]; rv20 = tok_v["tail"][20][0] / tok_v["sync"][20][0]
        terms.append(rv20 / rv10); out.update(R_v_10=rv10, R_v_20=rv20)
    Sc = rtB[0] * max(1.0, median(terms))
    out.update(terms=terms, S=Sc, call="tail" if Sc < 1 else "sync")
    # comparators named in amendment 3
    out["cmp_winner_11_20"] = "tail" if rtB[0] < 1 else "sync"
    S2 = rtB[0] * max(1.0, (terms[0] + terms[1]) / 2)
    out["cmp_two_term"] = dict(S=S2, call="tail" if S2 < 1 else "sync")
    g = lambda lo, hi: rt(T, lo, hi)[0] - 1
    dt = (10 / 7.5) * (g(11, 20) - g(6, 10))
    dw = (10 / 7.5) * 0.5 * ((rt(AT, 11, 20)[0] - rt(AT, 6, 10)[0]) + (rt(KT, 11, 20)[0] - rt(KT, 6, 10)[0]))
    gh = g(11, 20) + 1.5 * median([dt, dw])
    out["cmp_projection"] = dict(g_hat=gh, call="tail" if gh < -0.02 else "sync")
    return out


def main():
    sync_dir, tail_dir, tokdir = sys.argv[1:4]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokdir)
    S, hs = rows(sync_dir); Tl, ht = rows(tail_dir)
    for name, r in (("sync", S), ("tail", Tl)):
        miss = [i for i in range(1, 21) if i not in r]
        assert not miss, f"{name} lacks updates {miss}"
    v = {k: {j: vlen(d, j, tok) for j in (10, 20)} for k, d in (("sync", sync_dir), ("tail", tail_dir))}
    res = dict(inputs=dict(sync_rows_1_20_sha256=hs, tail_rows_1_20_sha256=ht,
                           val=dict((k, {j: dict(mean_tokens=x[0], n=x[1], sha256=x[2]) for j, x in vv.items()}) for k, vv in v.items())),
               registered=rule(S, Tl, v), sensitivity_stall_filter=rule(filt(S), filt(Tl), v))
    txt = json.dumps(res, indent=1, sort_keys=True, default=str)
    print(txt)
    print("RESULT_SHA256", hashlib.sha256(txt.encode()).hexdigest())


if __name__ == "__main__":
    main()
