"""cluster_stability.py
community type のブートストラップ安定性（Hennig 2007, Comput Stat Data Anal 52:258-271）

実行順: supp_fig_sil.py（sil_cache.pkl を作成）と cst2.py（cst_v2.pkl）の後。
    python cluster_stability.py          # k = 8 のみ
    python cluster_stability.py 2 8      # k = 2 と k = 8
    python cluster_stability.py 2 3 4 5 6 7 8 9 10 11 12   # 全 k（k 別の要約 cluster_stability_by_k.csv も出力）
    python cluster_stability.py --reselect 8               # 感度分析: 再標本ごとに特徴量を選び直す

方法
  1. 距離行列（21 特徴量の Jensen-Shannon 距離）と特徴量の選択は固定する。
  2. 再標本化を B 回行い、そのつど同じ PAM（BUILD + SWAP）を同じ k でやり直す。
       infant : 児を復元抽出し、選ばれた児の全検体を入れる（児内相関を保つ。主解析）
       sample : 検体を復元抽出する（Hennig の標準的な方法。参考）
  3. 元の各 type について、再標本に含まれた検体（重複は1つに数える）の範囲で、
     最もよく一致するブートストラップ側クラスターとの Jaccard 係数を求める。
  4. type ごとに Jaccard の平均、>= 0.75（recovered）と <= 0.5（dissolved）の割合を報告する。

解釈の目安（Hennig 2007; R の fpc::clusterboot の説明）
  平均 Jaccard >= 0.75 安定 / 0.60-0.75 パターンはあるが所属は不確実 / < 0.60 信頼できない

感度分析（--reselect）
  児ブートストラップの各回で、再標本に対して元と同じ基準（平均 0.01% 以上、検出率 10% 以上）で特徴量を
  選び直し、再正規化、Jensen-Shannon 距離の再計算、PAM をやり直す。再標本の系列は特徴量固定の解析と
  同じ（同じ seed）なので、2 つの結果の差は特徴量選択の影響だけを表す。Jaccard の定義は主解析と同じ。

乱数: seed 20260726（auc_table.py と同じ）。
"""
import sys, pickle
import numpy as np, pandas as pd

B = 1000
SEED = 20260726
RESELECT = "--reselect" in sys.argv[1:]
KS = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [8]

# ---------- 入力 ----------
D, ks, avg, msil, store = pickle.load(open("sil_cache.pkl", "rb"))
cst = pd.read_pickle("cst_v2.pkl")
meta = pd.read_pickle("meta.pkl")

siid = cst.siid.values
n = len(D)
assert len(siid) == n, "cst_v2.pkl と距離行列の検体数が一致しません"
assert (cst.cluster.values == store[8][1]).all(), "cst_v2.pkl と sil_cache.pkl の k=8 の割り当てが一致しません"
m = meta.drop_duplicates("siid").set_index("siid").reindex(siid)
assert m.case.notna().all(), "meta.pkl に無い検体があります"
case = m.case.values
cases = sorted(set(case))
idx = {c: np.flatnonzero(case == c) for c in cases}
print(f"検体 {n}  児 {len(cases)}  B = {B}  seed = {SEED}")

NAME8 = {0: "C5", 1: "C2", 2: "C4", 3: "C8", 4: "C3", 5: "C6", 6: "C7", 7: "C1"}   # supp_fig_sil.py と同じ対応


# ---------- PAM ----------
def pam_ref(D, k):
    """cst2.py の実装そのまま（照合用）"""
    n = len(D); med = [int(np.argmin(D.sum(1)))]
    while len(med) < k:
        cur = D[:, med].min(1); best, bg = None, -np.inf
        for c in range(n):
            if c in med: continue
            gain = np.maximum(cur - D[:, c], 0).sum()
            if gain > bg: bg, best = gain, c
        med.append(best)
    imp = True
    while imp:
        imp = False; cost = D[:, med].min(1).sum()
        for mi in range(k):
            for h in range(n):
                if h in med: continue
                tr = med.copy(); tr[mi] = h; c = D[:, tr].min(1).sum()
                if c < cost - 1e-12: med, cost, imp = tr, c, True
    return np.array(med), np.argmin(D[:, med], 1)


def colsum(M):
    """列ごとの和。pam_ref の 1 次元 .sum() と同じ加算順序になるよう連続配列にしてから足す"""
    return np.ascontiguousarray(M.T).sum(1)


def pam_fast(D, k):
    """pam_ref と同じ探索順・同じ採否規則で、候補のコストだけをまとめて計算する"""
    n = len(D); med = [int(np.argmin(D.sum(1)))]
    while len(med) < k:
        cur = D[:, med].min(1)
        gain = colsum(np.maximum(cur[:, None] - D, 0))
        gain[med] = -np.inf
        med.append(int(np.argmax(gain)))            # 同値なら最初の候補（pam_ref と同じ）
    imp = True
    while imp:
        imp = False; cost = D[:, med].min(1).sum()
        for mi in range(k):
            others = [x for j, x in enumerate(med) if j != mi]
            oth = set(others)
            cand = colsum(np.minimum(D[:, others].min(1)[:, None], D))   # med[mi] を h に替えたときのコスト
            for h in range(n):
                if h in oth or h == med[mi]: continue
                if cand[h] < cost - 1e-12:
                    med[mi] = h; cost = cand[h]; imp = True
    med = np.array(med)
    return med, np.argmin(D[:, med], 1)


# ---------- 特徴量の選び直し（--reselect のときだけ使う） ----------
def jsd_matrix(P):
    """Jensen-Shannon 距離（底 2、平方根）。JSD = (H(p log p) + H(q log q)) / 2 - sum m log m をまとめて計算"""
    def xlogx(A):
        return A * np.log2(np.where(A > 0, A, 1.0))
    H = xlogx(P).sum(1); n = len(P); Dm = np.zeros((n, n))
    for i in range(n):
        Dm[i] = np.sqrt(np.maximum(0.5 * (H[i] + H) - xlogx(0.5 * (P[i] + P)).sum(1), 0.0))
    Dm = 0.5 * (Dm + Dm.T); np.fill_diagonal(Dm, 0.0)
    return Dm


if RESELECT:
    X = pd.read_pickle("feature_table.pkl"); g = pd.read_pickle("genus.pkl").set_index("siid")
    tot_all = g[[c for c in g.columns if c not in ("Sample", "total_all")]].sum(axis=1)
    rel = X.div(tot_all, axis=0) * 100; rel = rel.where(rel >= 0.01, 0.0)     # cst2.py と同じ前処理
    assert (rel.index.values == siid).all(), "feature_table.pkl と cst_v2.pkl の検体順が一致しません"
    REL = rel.values
    keep0 = (REL.mean(0) >= 0.01) & ((REL > 0).mean(0) >= 0.10)
    P0 = REL[:, keep0] / REL[:, keep0].sum(1, keepdims=True)
    D0 = jsd_matrix(P0)
    print(f"特徴量の選び直し: 全データでは {int(keep0.sum())} 特徴量。"
          f"再計算した距離行列とキャッシュの最大差 = {np.abs(D0 - D).max():.2e}")
    assert np.abs(D0 - D).max() < 1e-9 and np.array_equal(pam_fast(D0, 8)[1], store[8][1]), "距離の再計算が元の解析と一致しません"


def dist_reselect(ix):
    """再標本 ix に対して特徴量を選び直し、距離行列を作り直す。戻り値 = (距離行列, 特徴量数)"""
    R = REL[ix]                                         # 重複を含む再標本で基準を評価する
    keep = (R.mean(0) >= 0.01) & ((R > 0).mean(0) >= 0.10)
    u, inv = np.unique(ix, return_inverse=True)
    Pu = REL[u][:, keep]; Pu = Pu / Pu.sum(1, keepdims=True)
    return jsd_matrix(Pu)[np.ix_(inv, inv)], int(keep.sum())


# ---------- 再標本化 ----------
def draw(scheme, rng):
    if scheme == "infant":
        pick = rng.integers(0, len(cases), len(cases))
        return np.concatenate([idx[cases[i]] for i in pick])
    return rng.integers(0, n, n)


def jaccard_max(lab0, ix, labb, k):
    """元の各クラスターと、最も一致するブートストラップ側クラスターとの Jaccard 係数"""
    u, first = np.unique(ix, return_index=True)       # 重複検体は1つに数える
    a = lab0[u]; b = labb[first]
    ct = np.zeros((k, k)); np.add.at(ct, (a, b), 1)
    na = ct.sum(1, keepdims=True); nb = ct.sum(0, keepdims=True)
    J = (ct / (na + nb - ct)).max(1)                  # nb >= 1（メドイドを含む）なので分母は正
    J[na[:, 0] == 0] = np.nan                         # 元クラスターの検体が1つも入らなかった回
    return J


# ---------- 照合: 高速版が元の実装と一致するか ----------
PAM = pam_fast
rng = np.random.default_rng(SEED)
ok = True
for k in KS:
    med_f, lab_f = pam_fast(D, k)
    if not (np.array_equal(lab_f, store[k][1]) and np.array_equal(med_f, store[k][0])):
        ok = False
for scheme in ("infant", "sample"):
    for _ in range(3):
        ix = draw(scheme, rng); Db = D[np.ix_(ix, ix)]
        for k in KS:
            mr, lr = pam_ref(Db, k); mf, lf = pam_fast(Db, k)
            if not (np.array_equal(mr, mf) and np.array_equal(lr, lf)):
                ok = False
if ok:
    print("照合: 高速版 PAM は cst2.py の実装と一致（全データ + 再標本 6 組）")
else:
    PAM = pam_ref
    print("照合: 不一致があったため cst2.py の実装をそのまま使用します（時間がかかります）")


# ---------- 本体 ----------
def run(k, lab0, scheme, reselect=False):
    rng = np.random.default_rng(SEED)                 # スキームごとに同じ seed から開始（再標本の系列が揃う）
    J = np.full((B, k), np.nan); nf = []
    for b in range(B):
        ix = draw(scheme, rng)
        if reselect:
            Db, f = dist_reselect(ix); nf.append(f)
        else:
            Db = D[np.ix_(ix, ix)]
        _, labb = PAM(Db, k)
        J[b] = jaccard_max(lab0, ix, labb, k)
    return (J, np.array(nf)) if reselect else J


def summarise(J):
    miss = np.isnan(J)                                # その type が再標本に入らなかった回は集計から除く
    return (np.nanmean(J, 0), np.nanmean(np.where(miss, np.nan, J >= 0.75), 0) * 100,
            np.nanmean(np.where(miss, np.nan, J <= 0.5), 0) * 100, miss.sum(0))


pd.set_option("display.width", 200)
summary = []
c2_k8 = np.flatnonzero(store[8][1] == 1)              # k = 8 で C2 に分類された 40 検体
for k in KS:
    lab0 = store[k][1]
    Ji = run(k, lab0, "infant"); Js = run(k, lab0, "sample")
    mi_, ri_, di_, xi_ = summarise(Ji); ms_, rs_, ds_, xs_ = summarise(Js)
    rows = []
    for c in range(k):
        rows.append(dict(
            type=NAME8[c] if k == 8 else f"k{k}-{c}",
            samples=int((lab0 == c).sum()),
            infants=len(set(case[lab0 == c])),
            infant_mean_J=round(mi_[c], 3), infant_pct_ge075=round(ri_[c], 1), infant_pct_le05=round(di_[c], 1),
            sample_mean_J=round(ms_[c], 3), sample_pct_ge075=round(rs_[c], 1), sample_pct_le05=round(ds_[c], 1),
            reps_without_type=int(xi_[c]),
        ))
    if RESELECT:
        Jr, nf = run(k, lab0, "infant", reselect=True)
        mr_, rr_, dr_, _ = summarise(Jr)
        for c in range(k):
            rows[c].update(reselect_mean_J=round(mr_[c], 3), reselect_pct_ge075=round(rr_[c], 1),
                           reselect_pct_le05=round(dr_[c], 1))
        same = np.nanmean(np.isclose(Jr, Ji, equal_nan=True).all(1)) * 100
        print(f"\n[k = {k}] 特徴量の選び直し: 特徴量数 中央値 {int(np.median(nf))}（範囲 {nf.min()}–{nf.max()}）、"
              f"固定時と全 type の Jaccard が同じだった回 {same:.1f}%")
    t = pd.DataFrame(rows).sort_values("type").reset_index(drop=True)
    print(f"\n=== k = {k}: クラスター別ブートストラップ安定性（B = {B}） ===")
    print(t.to_string(index=False))
    print(f"全 type の平均 Jaccard: 児ブートストラップ {np.nanmean(mi_):.3f} / 検体ブートストラップ {np.nanmean(ms_):.3f}")
    t.to_csv(f"cluster_stability_k{k}.csv", index=False)
    ce = int(np.bincount(lab0[c2_k8], minlength=k).argmax())   # C2 の検体を最も多く含むクラスター
    summary.append(dict(
        k=k, silhouette=round(avg[ks.index(k)], 4), entero_samples=int((lab0 == ce).sum()),
        entero_infant_mean_J=round(mi_[ce], 3), entero_sample_mean_J=round(ms_[ce], 3),
        all_types_mean_J=round(np.nanmean(mi_), 3), min_J=round(np.nanmin(mi_), 3),
        n_types_ge075=int((mi_ >= 0.75).sum()), n_types_lt060=int((mi_ < 0.60).sum())))
    np.save(f"cluster_stability_k{k}_infant.npy", Ji)
    print(f"saved: cluster_stability_k{k}.csv")
if len(summary) > 1:
    s_ = pd.DataFrame(summary)
    print("\n=== k 別の要約（児ブートストラップ。entero = k = 8 の C2 検体を最も多く含むクラスター） ===")
    print(s_.to_string(index=False))
    s_.to_csv("cluster_stability_by_k.csv", index=False)
    print("saved: cluster_stability_by_k.csv")
print("\n列の意味: mean_J = Jaccard の平均, pct_ge075 = 0.75 以上だった回の割合, pct_le05 = 0.5 以下だった回の割合,"
      "\n          reps_without_type = その type の検体が1つも入らなかった回数（児ブートストラップ）")
