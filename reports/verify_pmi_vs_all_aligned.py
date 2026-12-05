"""One-shot read-only check: stage2 fixed to `aligned`, PMI-selected views vs all views.

All-views rows come from three_stage_multiview_results_all_view_vs_pmi_summary.csv
(PMI rows there use mean_views and are ignored); PMI+aligned rows come from
three_stage_multiview_results_position_mode_summary.csv. Cross-file comparability
is asserted before any numbers are printed.
"""
import csv

KS = ("R@1", "R@5", "R@10", "R@20")
ROOT = r"C:\Users\chenjc\PycharmProjects\mllm_cross_modal_retrieval\reports"
A = ROOT + r"\three_stage_multiview_results_all_view_vs_pmi_summary.csv"
B = ROOT + r"\three_stage_multiview_results_position_mode_summary.csv"

def load(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

allv, pmiv = {}, {}
for r in load(A):
    if r["experiment"] == "all_views" and r["stage2_scorer"] == "aligned":
        k = (r["dataset"], r["query_direction"], r["model_name"], r["stage"])
        assert k not in allv, ("dup", k)
        allv[k] = r
for r in load(B):
    if r["stage2_scorer"] == "aligned" and r["pmi"] in ("1", "True", "true"):
        k = (r["dataset"], r["query_direction"], r["model_name"], r["stage"])
        assert k not in pmiv, ("dup", k)
        pmiv[k] = r

assert len(allv) == 36 and len(pmiv) == 36, (len(allv), len(pmiv))
assert set(allv) == set(pmiv), set(allv) ^ set(pmiv)

settings = sorted({k[:3] for k in allv})
assert len(settings) == 12
for ds, dr, mn in settings:
    ra, rb = allv[(ds, dr, mn, "stage1")], pmiv[(ds, dr, mn, "stage1")]
    for m in KS:
        assert abs(float(ra[m]) - float(rb[m])) < 1e-12, ("stage1 mismatch", ds, dr, mn, m)
    assert ra["views_fingerprint"] == rb["views_fingerprint"], (ds, dr, mn)
    assert ra["selected_count"] == rb["selected_count"], (ds, dr, mn)
    assert ra["selected_labels"] == rb["selected_labels"], (ds, dr, mn)
    assert ra["stage2_depth"] == rb["stage2_depth"] == "200", (ds, dr, mn)

def vals(key):
    return [float(allv[key][m]) * 100 for m in KS]
def pvals(key):
    return [float(pmiv[key][m]) * 100 for m in KS]
def fmt(v):
    return " / ".join(f"{x:.2f}" for x in v)
def fmts(v):
    return " / ".join(f"{x:+.2f}" for x in v)

SHORT = {"llava-hf-llama3-llava-next-8b-hf": "LLaVA-NeXT-8B",
         "llava-hf-llava-v1.6-mistral-7b-hf": "LLaVA-1.6-Mistral-7B"}
LBL = {("CUHK-PEDES", "text->image"): "CUHK-PEDES",
       ("RSTPReid", "text->image"): "RSTPReid",
       ("flickr", "image->text"): "flickr i2t",
       ("flickr", "text->image"): "flickr t2i",
       ("llava", "image+text->text"): "llava",
       ("webqa", "text->image+text"): "webqa"}
MODELS = sorted({s[2] for s in settings})

sc = ("CUHK-PEDES", "text->image", "llava-hf-llava-v1.6-mistral-7b-hf", "stage3")
assert abs(pvals(sc)[0] - 29.759584145549056) < 1e-9 and abs(vals(sc)[0] - 28.281351526965565) < 1e-9
wk = ("webqa", "text->image+text", "llava-hf-llava-v1.6-mistral-7b-hf", "stage3")
assert allv[wk]["R@5"] == pmiv[wk]["R@5"] == "0.8211867781760255"
print("spot checks OK")

for stage in ("stage3", "stage2"):
    print()
    print(f"=== {stage} per setting (R@1/R@5/R@10/R@20, %) ===")
    print("model | dataset | all_views | pmi | delta(pmi-all)")
    for mn in MODELS:
        for ds, dr, m2 in settings:
            if m2 != mn:
                continue
            k = (ds, dr, mn, stage)
            print(f"{SHORT[mn]} | {LBL[(ds, dr)]} | {fmt(vals(k))} | {fmt(pvals(k))} | "
                  f"{fmts([p - a for p, a in zip(pvals(k), vals(k))])}")

def avg(rows):
    return [sum(r[i] for r in rows) / len(rows) for i in range(4)]
def wtl(pairs):
    out = []
    for i in range(4):
        w = sum(1 for p, a in pairs if p[i] - a[i] > 1e-9)
        t = sum(1 for p, a in pairs if abs(p[i] - a[i]) <= 1e-9)
        out.append(f"{w}-{t}-{len(pairs) - w - t}")
    return out

for stage in ("stage3", "stage2"):
    print()
    print(f"=== {stage} per-model averages (6 settings) ===")
    for mn in MODELS:
        keys = [(ds, dr, mn, stage) for ds, dr, m2 in settings if m2 == mn]
        a, p = avg([vals(k) for k in keys]), avg([pvals(k) for k in keys])
        pairs = [(pvals(k), vals(k)) for k in keys]
        print(f"{SHORT[mn]} | all {fmt(a)} | pmi {fmt(p)} | "
              f"delta {fmts([p[i] - a[i] for i in range(4)])} | w/t/l {wtl(pairs)}")

for stage in ("stage3", "stage2"):
    print()
    print(f"=== {stage} per-model averages (5 datasets, flickr merged) ===")
    for mn in MODELS:
        per = {}
        for ds, dr, m2 in settings:
            if m2 != mn:
                continue
            k = (ds, dr, mn, stage)
            per.setdefault("flickr" if ds == "flickr" else ds, []).append((pvals(k), vals(k)))
        pm = [avg([p for p, _ in v]) for v in per.values()]
        am = [avg([a for _, a in v]) for v in per.values()]
        pairs = [x for v in per.values() for x in v]
        print(f"{SHORT[mn]} | all {fmt(avg(am))} | pmi {fmt(avg(pm))} | "
              f"delta {fmts([avg(pm)[i] - avg(am)[i] for i in range(4)])} | w/t/l {wtl(pairs)}")
