"""Numeros da secao da dissertacao (2026-12-19), 56 sequencias, 6 descritores.
 auc     : AUC da previsao de falha por familia; entre cenas (treina numa, testa na
           outra) e dentro da cena (dobras por sequencia-mae), para medir a perda ao trocar de cena
 hibrido : SP>SIFT, AKAZE>SIFT, SP>AKAZE, AKAZE>SP (LightGBM, LEVE+inliers), 5 sementes,
           teste pareado contra o SIFT fixo
Saidas: dados/diss_auc.csv, dados/diss_hibrido.csv"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import avaliar_v2 as A, dados as D, politicas as PO, politicas_v4 as P4
from caracteristicas import GRUPOS
warnings.filterwarnings("ignore")
W = A.carregar(); F = PO.falhas(W); ROT = W.ROTA.values

def X(W, fam, d):
    v = []
    if "IMG" in fam: v.append(W[GRUPOS["IMG"]].values)
    if "PAR" in fam: v.append(W[GRUPOS["PAR"]].values)
    if "SOB" in fam: v.append(W[["voo_sobrep"]].values)
    if "VOO" in fam: v.append(W[GRUPOS["VOO"]].values)
    if "INL" in fam: v.append(PO.feats_posteriori(W, d))
    return np.column_stack(v)

def mae(c):
    """Sequencias reamostradas da mesma gravacao ficam na mesma dobra."""
    f, r, s = c.split("/")
    if f == "SOBREP" or s == "M0.5": return r + "M0.5"
    if f == "ALTITUDE": return r + s.split("N")[0]
    return r + s

FAMS = {"textura": ["IMG"], "correlacao": ["PAR"], "plano": ["VOO"], "correlacao+plano": ["PAR", "VOO"],
        "inliers": ["INL"], "correlacao+plano+inliers": ["PAR", "VOO", "INL"]}

def auc():
    M = W.CELULA.map(mae).values; rows = []
    for j, d in enumerate(D.POOL):
        y = F[:, j]
        for nome, fam in FAMS.items():
            XX = X(W, fam, d)
            for r in ("FLORESTA", "URBANO"):
                te = ROT == r
                p = PO._proba(PO._fit_clf("lgbm", XX[~te], y[~te]), XX[te])
                entre = roc_auc_score(y[te], p)
                idx = np.where(te)[0]; g = M[idx]; pp = np.zeros(len(idx))
                us = np.unique(g); dobra = {u: i % 5 for i, u in enumerate(np.random.default_rng(0).permutation(us))}
                fd = np.array([dobra[u] for u in g])
                for k in range(5):
                    a, b = idx[fd != k], fd == k
                    if b.any(): pp[b] = PO._proba(PO._fit_clf("lgbm", XX[a], y[a]), XX[idx[b]])
                rows.append(dict(desc=D.CURTO[d], familia=nome, teste=r, auc_entre=entre,
                                 auc_dentro=roc_auc_score(y[te], pp), n=int(te.sum()), falhas=int(y[te].sum())))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(D.DADOS, "diss_auc.csv"), index=False)
    print(R.groupby(["desc", "teste"])[["n", "falhas"]].first().T.to_string())
    for c in ("auc_entre", "auc_dentro"):
        print("\n", c); print(R.pivot_table(index="familia", columns="desc", values=c).loc[list(FAMS)].round(2).to_string())
    print("\nentre, por cena de teste"); print(R.pivot_table(index="familia", columns=["teste", "desc"], values="auc_entre").loc[list(FAMS)].round(2).to_string())

def hibrido():
    SP, AK, SI = "SUPERPOINT_GPU", "AKAZE", "SIFT"; orig = PO._clf; L = []
    for s in range(5):
        PO._clf = lambda t, seed=0, s=s: orig(t, s)
        for teste in ("URBANO", "FLORESTA"):
            tr = W[ROT != teste].reset_index(drop=True); te = W[ROT == teste].reset_index(drop=True)
            ref = np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(SI))])
            for a, b in ((SP, SI), (AK, SI), (SP, AK), (AK, SP)):
                pol = P4.HibridoAlvo("lgbm", a, b).fit(tr); ops, _ = PO.ajustar(tr, pol, ref)
                for op, p in ops.items():
                    for c, e, cu, fr in PO.avaliar(te, pol, p):
                        L.append(dict(pol=pol.nome, op=op, s=s, p=p, cel=c, e=e, custo=cu, esc=fr[D.POOL.index(b)]))
            if s == 0:
                for nome, po in [("FIXO_" + D.CURTO[d], PO.Fixo(d)) for d in (SI, SP, AK)] + [("IDEAL6", PO.Oraculo(D.POOL)), ("IDEAL_SP_SIFT", PO.Oraculo([SP, SI])), ("IDEAL_AK_SIFT", PO.Oraculo([AK, SI]))]:
                    for c, e, cu, fr in PO.avaliar(te, po):
                        L.append(dict(pol=nome, op="", s=0, p=None, cel=c, e=e, custo=cu, esc=np.nan))
    L = pd.DataFrame(L); L.to_csv(os.path.join(D.DADOS, "diss_hibrido.csv"), index=False)
    L["fonte"] = L.cel.str.split("/").str[0]; L["rota"] = L.cel.str.split("/").str[1]
    sift = L[L.pol == "FIXO_SIFT"].set_index("cel").e
    pr = L.groupby(["pol", "op", "s"]).agg(media=("e", "mean"), mediana=("e", "median"), pior=("e", "max"), custo=("custo", "mean"), esc=("esc", "mean"))
    print(pr.groupby(level=[0, 1]).agg(["min", "median", "max"]).round(3).to_string())
    print("\nlimiares:", L.dropna(subset=["p"]).assign(teste=L.rota).groupby(["pol", "op", "teste"]).p.unique().to_string())
    print("\npor estudo (media sobre sementes)"); print(L.pivot_table(index=["pol", "op"], columns=["fonte", "rota"], values="e").round(3).to_string())
    rng = np.random.default_rng(0)
    print("\ncontra SIFT: pol, media dif, IC95 bootstrap por gravacao, vitorias/derrotas/empates, p Wilcoxon")
    for (po, op), g in L[L.op != ""].groupby(["pol", "op"]):
        d = g.groupby("cel").e.mean() - sift; m = d.index.map(mae); gs = d.groupby(np.array(m)); u = [x.values for _, x in gs]
        bs = [np.concatenate([u[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(4000)]
        print(po, op, round(d.mean(), 3), np.percentile(bs, [2.5, 97.5]).round(3), (d < -1e-3).sum(), (d > 1e-3).sum(), (d.abs() <= 1e-3).sum(), round(wilcoxon(d).pvalue, 3))

{"auc": auc, "hibrido": hibrido}[sys.argv[1]]()
