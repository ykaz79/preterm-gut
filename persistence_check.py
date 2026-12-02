"""persistence_check.py
C2 の自己保持が「型の区切り方」に依存していないかを確認する。
  1. k = 2〜12 で、Enterobacteriaceae 優位クラスター（k = 8 の C2 検体を最も多く含むクラスター）の自己保持
  2. k = 8 で、Bifidobacterium 関連 4 型（C1, C3, C4, C5）を 1 群にまとめたときの自己保持
  3. クラスタリングを使わず、属の相対存在量が閾値以上である状態の自己保持
実行順: supp_fig_sil.py と cst2.py の後。児の識別子は出力しない。
自己保持 = 隣接する採取時期の両方に解析可能な検体があり、前の時期にその状態だった遷移のうち、次の時期も同じ状態だった割合。
"""
import pickle, numpy as np, pandas as pd

D, ks, avg, msil, store = pickle.load(open("sil_cache.pkl", "rb"))
meta = pd.read_pickle("meta.pkl"); cst = pd.read_pickle("cst_v2.pkl")
X = pd.read_pickle("feature_table.pkl"); g = pd.read_pickle("genus.pkl").set_index("siid")
siid = cst.siid.values
den = g[[c for c in g.columns if c not in ("Sample", "total_all")]].sum(axis=1)
rel = (X.div(den, axis=0) * 100).loc[siid]
m = meta.drop_duplicates("siid").set_index("siid").reindex(siid)
case, t = m.case.values, m.t.values
NAME8 = {0: "C5", 1: "C2", 2: "C4", 3: "C8", 4: "C3", 5: "C6", 6: "C7", 7: "C1"}


def retention(flag):
    """flag: 各検体がその状態かどうか。戻り値 = (保持, 遷移総数, 寄与した児の数)"""
    dd = pd.DataFrame({"case": case, "t": t, "f": np.asarray(flag, bool)}); tot = hit = 0; inf = set()
    for c, s in dd.groupby("case"):
        s = s.sort_values("t"); ts = s.t.tolist(); f = s.f.tolist()
        for i in range(len(s) - 1):
            if ts[i + 1] - ts[i] != 1 or not f[i]: continue
            tot += 1; hit += int(f[i + 1]); inf.add(c)
    return hit, tot, len(inf)


def fmt(h, n): return f"{h}/{n} ({h / n * 100:.1f}%)" if n else "—"


pd.set_option("display.width", 200)
print("=== 1. k 別: Enterobacteriaceae 優位クラスターの自己保持 ===")
c2 = np.flatnonzero(store[8][1] == 1); rows = []
for k in ks:
    lab = store[k][1]; ce = int(np.bincount(lab[c2], minlength=k).argmax())
    h, n, ni = retention(lab == ce)
    others = [retention(lab == c) for c in range(k) if c != ce]
    rows.append(dict(k=k, samples=int((lab == ce).sum()), infants=len(set(case[lab == ce])),
                     retention=fmt(h, n), infants_contributing=ni,
                     highest_other=max(f"{a / b * 100:.1f}%" for a, b, _ in others if b)))
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. k = 8: 型ごとの自己保持と、Bifidobacterium 関連 4 型をまとめた場合 ===")
lab = store[8][1]
for c in sorted(range(8), key=lambda c: NAME8[c]):
    h, n, ni = retention(lab == c); print(f"  {NAME8[c]}: {fmt(h, n)}  児 {ni}")
bif = np.isin(lab, [c for c in range(8) if NAME8[c] in ("C1", "C3", "C4", "C5")])
h, n, ni = retention(bif); print(f"  C1+C3+C4+C5（{int(bif.sum())} 検体）: {fmt(h, n)}  児 {ni}")

print("\n=== 3. クラスタリング不使用: 属の相対存在量が閾値以上である状態の自己保持 ===")
rows = []
for gname in ["Klebsiella", "Bifidobacterium", "Staphylococcus", "Enterococcus", "Escherichia", "Lacticaseibacillus", "Clostridium"]:
    r = dict(genus=gname)
    for thr in (10, 20, 30, 50):
        f = rel[gname].values >= thr; h, n, ni = retention(f)
        r[f">={thr}%"] = fmt(h, n); r[f"n>={thr}%"] = int(f.sum())
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
h, n, ni = retention(rel["Klebsiella"].values >= 22.7)
print(f"\nKlebsiella >= 22.7%（Supplementary Table S9 の閾値）: {fmt(h, n)}  児 {ni}")
