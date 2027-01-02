"""R49 Dev-only checks and aggregate tables. No feature/utterance export."""
import csv
import json
from hashlib import sha256
from collections import defaultdict, Counter
from statistics import mean, stdev
from reproduce import SEEDS, LABELS, INPUT, DEV

GROUPS = ("opening", "later_first", "consecutive", "return")
EXTRA = {"IEMOCAP": ("changed", "unchanged"), "MELD": ("both_visible", "S_only", "M_only", "neither")}
SIZES = {"IEMOCAP": (20,20,310,630,201,429), "MELD": (114,229,212,554,450,22,32,50)}
STRATA = "dataset seed experiment train_rule stratum n pred_different only_S_correct only_M_correct both_correct both_wrong net_S_minus_M".split()
MARK = "dialogue_id turn speaker_id true_id visible_A visible_V visible_T".split()


def check(value, code):
    if not value:
        raise ValueError(code)


def sha(data):
    return sha256(data).hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def write(p, rows, keys=None):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(folder, rows):
    write(folder/"strata.csv", rows, STRATA)
    lookup = defaultdict(list)
    for r in rows:
        lookup[tuple(str(r[k]) for k in ("dataset", "experiment", "train_rule", "stratum"))].append(r)
    out = []
    for key, block in lookup.items():
        seeds = sorted(int(r["seed"]) for r in block)
        check(len(set(seeds)) == len(seeds), "duplicate_stratum")
        if tuple(seeds) != SEEDS:
            continue
        for metric in STRATA[6:]:
            x = [int(r[metric]) for r in block]
            out.append(dict(zip(("dataset","experiment","train_rule","stratum"), key),
                            n_per_seed=block[0]["n"], metric=metric, mean_count=mean(x), sd_count=stdev(x),
                            positive_seeds=sum(v > 0 for v in x) if metric == STRATA[-1] else ""))
    write(folder/"strata_summary.csv", out, "dataset experiment train_rule stratum n_per_seed metric mean_count sd_count positive_seeds".split())


def describe(ds, rows):
    """All keys and masks bound to the original history. Labels used for scoring and strata only."""
    idx = defaultdict(list)
    dialogs, truth, refs, seen = [], [], [], {}
    pos = Counter()
    tokens = []
    for i,r in enumerate(rows):
        did = r["dialogue_id"]
        t, sp, y, a, v, text = [int(r[k]) for k in MARK[1:]]
        check(t == pos[did] and (not t or dialogs[-1] == "d"+did[1:]), "dialogue_order")
        pos[did] += 1
        check(did == ds[0].lower()+f"{len(pos):04d}" and 0 <= y < len(LABELS[ds]), "order_or_class")
        check(set((a,v,text)) <= {0,1}, "invalid_mask")
        tokens.append([did,t,sp,y,a,v,text])
        dialogs.append("d"+did[1:])
        truth.append(y)
        j = seen.get((did,sp))
        refs.append((None,None) if j is None else (int(rows[j]["turn"]),t-1))
        group = 0 if not t else 1 if j is None else 2 if j == i-1 else 3
        idx[GROUPS[group]].append(i)
        if group == 3:
            if ds == "IEMOCAP":
                sub = int(y == truth[j])
            else:
                s, m = [bool(v and int(rows[p]["visible_V"])) for p in (j,i-1)]
                sub = (0 if s else 2) + (0 if m else 1)
            idx[EXTRA[ds][sub]].append(i)
        seen[did,sp] = i
    check((len(pos),len(rows)) == DEV[ds] and tuple(len(idx[g]) for g in GROUPS+EXTRA[ds]) == SIZES[ds],
          "stratum_sizes")
    return dict(dialogues=dialogs, y=truth, refs=refs, idx=idx,
                identity=sha(json.dumps(tokens,separators=(",",":")).encode()))


def counts(ds, seed, exp, rule, inf, meta, preds):
    check(len(preds) == len(meta["y"]) and all(0 <= p < len(LABELS[ds]) for p in preds), "class_or_count")
    ctr = Counter(zip(meta["dialogues"],meta["y"],preds))
    return [dict(zip(INPUT,(ds,d,seed,rule,inf,exp,y,p,n))) for (d,y,p),n in sorted(ctr.items())]


def strata(ds, seed, exp, rule, meta, left, right):
    """Always S minus M, including for theta_M. Scope of 'local' is changed reference only."""
    out = []
    for group in (("return",) if exp == "local" else GROUPS) + EXTRA[ds]:
        inds = meta["idx"][group]
        diff = sc = mc = both = wrong = 0
        for i in inds:
            y = meta["y"][i]
            s,m = left[i],right[i]
            diff += s != m
            sc += s == y != m
            mc += m == y != s
            both += s == y == m
            wrong += s != y and m != y
        check(sc+mc+both+wrong == len(inds), "strata_count")
        out.append(dict(zip(STRATA,(ds,seed,exp,rule,group,len(inds),diff,sc,mc,both,wrong,sc-mc))))
    return out


def compare(ds, meta, pred, ref):
    n = len(pred)
    k = len(LABELS[ds])
    y = meta["y"]
    check(n == len(y) == int(ref["n"]) and all(0 <= p < k for p in pred), "invalid_population")
    a,b,c = Counter(y),Counter(pred),Counter(i for i,j in zip(y,pred) if i==j)
    correct = sum(c.values())
    score = 100 * sum(2*c[i]*a[i]/max(1,a[i]+b[i]) for i in range(k))/n
    return dict(correct=correct,wf1_pct=score,error_pp=(abs(score-float(ref["expected_native_wf1_pct"]))
                if ref.get("expected_native_wf1_pct") not in ("", None) else None),
                prediction_sha256=sha(bytes(pred)))
