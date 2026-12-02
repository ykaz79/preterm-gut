"""revision_tables.py
Additional descriptive tables for the revised manuscript.
Run after build_data.py, nd_decompose.py and cst2.py (uses meta.pkl, genus.pkl, feature_table.pkl, cst_v2.pkl).
No infant identifiers are printed.

  1. Supplementary Table S10: community types by sequencing batch and instrument
  2. Unit comparison of community types (infant level) with Benjamini-Hochberg adjustment
  3. Median relative abundance at T1 by unit (Staphylococcus, Lacticaseibacillus, Bifidobacterium)
  4. Self-retention of C2: infant-level bootstrap confidence interval (10,000 resamples), and by instrument
"""
import numpy as np, pandas as pd
from scipy import stats

SEED = 20260726
NAME = {0: "C5", 1: "C2", 2: "C4", 3: "C8", 4: "C3", 5: "C6", 6: "C7", 7: "C1"}   # as in supp_fig_sil.py

meta = pd.read_pickle("meta.pkl"); cst = pd.read_pickle("cst_v2.pkl")
X = pd.read_pickle("feature_table.pkl"); g = pd.read_pickle("genus.pkl").set_index("siid")
d = meta.drop_duplicates("siid").merge(cst, on="siid", how="inner")
d["type"] = d.cluster.map(NAME)
assert len(d) == 206
pd.set_option("display.width", 200)

print("=== 1. Community type x sequencing batch / instrument (samples) ===")
print(pd.crosstab(d.type, d.batch, margins=True).to_string())
print(pd.crosstab(d.type, d.instrument, margins=True)[["MiSeq", "i100", "All"]].to_string())

print("\n=== 2. Infants ever assigned to each type, by unit (Fisher's exact test; BH across eight types) ===")
ever = d.groupby(["case", "site"]).type.agg(set).reset_index()
rows = {}
for ty in sorted(NAME.values()):
    e = ever.assign(y=ever.type.apply(lambda s: ty in s))
    ct = pd.crosstab(e.site, e.y).reindex(columns=[False, True], fill_value=0)
    rows[ty] = dict(unit_A=f"{ct.loc['A', True]}/{ct.loc['A'].sum()}", unit_B=f"{ct.loc['B', True]}/{ct.loc['B'].sum()}",
                    P=stats.fisher_exact(ct.values)[1])
t = pd.DataFrame(rows).T
p = t.P.astype(float).sort_values()
adj = (p * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1].clip(upper=1)
t["P"] = t.P.astype(float).round(4); t["BH"] = adj.reindex(t.index).round(4)
print(t.to_string())

print("\n=== 3. Median relative abundance at T1 by unit (% of all taxonomically assigned reads) ===")
den = g[[c for c in g.columns if c not in ("Sample", "total_all")]].sum(axis=1)
rel = X.div(den, axis=0) * 100
t1 = d[d.t == 1]
for genus in ("Staphylococcus", "Lacticaseibacillus", "Bifidobacterium"):
    v = t1.assign(x=t1.siid.map(rel[genus])).groupby("site").x.agg(["median", "size"])
    print(f"{genus:20s} " + "  ".join(f"Unit {s}: {v.loc[s, 'median']:.1f}% (n = {int(v.loc[s, 'size'])})" for s in v.index))

print("\n=== 4. Self-retention of C2 ===")
per_infant, by_inst = [], {}
for case, s in d.groupby("case"):
    s = s.sort_values("t"); ts = s.t.tolist(); c2 = (s.type == "C2").tolist(); ins = s.instrument.tolist(); h = n = 0
    for i in range(len(s) - 1):
        if ts[i + 1] - ts[i] != 1 or not c2[i]: continue
        n += 1; h += int(c2[i + 1])
        key = ins[i] if ins[i] == ins[i + 1] else "across instruments"
        a = by_inst.setdefault(key, [0, 0]); a[0] += int(c2[i + 1]); a[1] += 1
    per_infant.append((h, n))
per_infant = np.array(per_infant)
h, n = per_infant.sum(0)
rng = np.random.default_rng(SEED); boot = []
for _ in range(10000):
    ix = rng.integers(0, len(per_infant), len(per_infant)); hh, nn = per_infant[ix].sum(0)
    if nn: boot.append(hh / nn)
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"C2: {h}/{n} ({h / n * 100:.1f}%), infants contributing {int((per_infant[:, 1] > 0).sum())}, "
      f"95% CI {lo * 100:.1f}-{hi * 100:.1f}% (10,000 resamples of infants; {len(boot)} with at least one transition)")
for k, (a, b) in by_inst.items():
    print(f"  {k}: {a}/{b}")
