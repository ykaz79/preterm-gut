"""platform_c2.py
C2（Klebsiella 優位型）と測定機種・バッチの関係を、検体単位と児単位で集計する。
実行順: build_data.py, nd_decompose.py, cst2.py の後（meta.pkl と cst_v2.pkl を使う）。
児の識別子は出力しない（件数のみ）。
"""
import numpy as np, pandas as pd
from scipy import stats

meta = pd.read_pickle("meta.pkl"); cst = pd.read_pickle("cst_v2.pkl")
d = meta.drop_duplicates("siid").merge(cst, on="siid", how="inner")   # 解析できた 206 検体
d["C2"] = (d.cluster == 1).astype(int)                                 # cluster 1 = C2（supp_fig_sil.py の対応）
assert len(d) == 206 and d.C2.sum() == 40
pd.set_option("display.width", 200)

print("=== 1. 検体単位: 機種別・バッチ別の C2 ===")
t = d.groupby("instrument").agg(samples=("C2", "size"), C2=("C2", "sum"))
t["pct"] = (t.C2 / t.samples * 100).round(1); print(t.loc[["MiSeq", "i100"]].to_string())
t = d.groupby("batch").agg(samples=("C2", "size"), C2=("C2", "sum"))
t["pct"] = (t.C2 / t.samples * 100).round(1); print(t.to_string())

print("\n=== 2. 児単位: 各機種で 1 検体以上測定された児のうち、その機種の検体で C2 に分類された児 ===")
g = d.groupby(["case", "instrument"]).agg(n=("C2", "size"), c2=("C2", "max")).reset_index()
t = g.groupby("instrument").agg(infants=("case", "size"), everC2=("c2", "sum"))
t["pct"] = (t.everC2 / t.infants * 100).round(1); print(t.loc[["MiSeq", "i100"]].to_string())

span = d.groupby("case").instrument.nunique()
both = span[span > 1].index; one = span[span == 1].index
print(f"\n両機種にまたがる児: {len(both)} / {len(span)}   片方のみ: {len(one)}")
# 片方の機種だけで測定された児（機種の比較が児間で独立になる）
e = d[d.case.isin(one)].groupby("case").agg(inst=("instrument", "first"), c2=("C2", "max"), site=("site", "first"))
ct = pd.crosstab(e.inst, e.c2).reindex(index=["MiSeq", "i100"], columns=[0, 1], fill_value=0)
print("\n片方の機種のみで測定された児: 機種 × C2 に一度でも分類")
print(ct.rename(columns={0: "never C2", 1: "ever C2"}).to_string())
print("Fisher の正確検定 P = %.3f" % stats.fisher_exact(ct.values)[1])

if len(both):
    b = d[d.case.isin(both)].sort_values(["case", "t"])
    w = b.groupby(["case", "instrument"]).C2.max().unstack()
    print("\n両機種にまたがる児（同一児内の比較）: MiSeq での C2 / i100 での C2")
    print(pd.crosstab(w["MiSeq"], w["i100"]).rename_axis(index="MiSeq で C2", columns="i100 で C2").to_string())
    print("時点の内訳（機種 × 採取時期）:")
    print(pd.crosstab(b.instrument, b.t).to_string())

print("\n=== 3. 採取時期の偏り: 機種 × 採取時期（検体数）と、時期別の C2 割合 ===")
print(pd.crosstab(d.instrument, d.t).loc[["MiSeq", "i100"]].to_string())
x = d.groupby(["t", "instrument"]).C2.agg(["sum", "size"]).unstack("instrument")
out = pd.DataFrame({
    "MiSeq": x[("sum", "MiSeq")].fillna(0).astype(int).astype(str) + "/" + x[("size", "MiSeq")].fillna(0).astype(int).astype(str),
    "i100": x[("sum", "i100")].fillna(0).astype(int).astype(str) + "/" + x[("size", "i100")].fillna(0).astype(int).astype(str)})
print(out.to_string())

print("\n=== 4. 施設別: 機種 × C2（検体 / 児） ===")
for s, ds in d.groupby("site"):
    a = ds.groupby("instrument").agg(samples=("C2", "size"), C2=("C2", "sum"))
    gi = ds.groupby(["case", "instrument"]).C2.max().reset_index().groupby("instrument").agg(infants=("case", "size"), everC2=("C2", "sum"))
    print(f"site = {s}"); print(a.join(gi).reindex(["MiSeq", "i100"]).to_string())

print("\n=== 5. C2 検体の児への集中 ===")
k = d[d.C2 == 1].groupby("case").size().sort_values(ascending=False)
print("C2 に分類された児:", len(k), " 検体数の分布:", k.values.tolist())
ki = d[d.C2 == 1].groupby(["instrument", "case"]).size()
for inst in ["MiSeq", "i100"]:
    v = ki.loc[inst].sort_values(ascending=False).values.tolist()
    print(f"  {inst}: {len(v)} 児, 検体数 {v}")
