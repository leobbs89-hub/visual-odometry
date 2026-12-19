"""O classificador ganha de regras de um limiar so? Mesma validacao entre cenas."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__)); sys.argv = ["x", "nada"]
import avaliar_v2 as A, dados as D, politicas as PO
warnings.filterwarnings("ignore")
W = A.carregar(); J = D.POOL.index
class RegraSobrep(PO.Politica):
    """Sem rodar o barato antes: sobreposicao planejada < s -> SIFT; senao o barato."""
    def __init__(s, a): s.a = J(a); s.nome = f"SOBREP_{D.CURTO[a]}|SIFT"; s.params = list(np.arange(0, 1.0, .05))
    def escolher(s, W, t):
        k = np.where(W.voo_sobrep.values < t, J("SIFT"), s.a)
        r = np.zeros((len(W), len(D.POOL)), bool); r[np.arange(len(W)), k] = True; return k, r
L = []
for teste in ("URBANO", "FLORESTA"):
    tr, te = [W[m].reset_index(drop=True) for m in (W.ROTA != teste, W.ROTA == teste)]
    sift = {c: e for c, e, *_ in PO.avaliar(te, PO.Fixo("SIFT"))}; ref = np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo("SIFT"))])
    for pol in (RegraSobrep("SUPERPOINT_GPU"), RegraSobrep("AKAZE"), PO.Cascata("SUPERPOINT_GPU", "SIFT"), PO.Cascata("AKAZE", "SIFT")):
        pol.fit(tr); ops, _ = PO.ajustar(tr, pol, ref)
        for op, p in ops.items():
            for c, e, cu, fr in PO.avaliar(te, pol, p): L.append(dict(pol=pol.nome, op=op, teste=teste, p=round(float(p), 2), c=c, e=e, cu=cu, s=sift[c], sift=fr[J("SIFT")]))
L = pd.DataFrame(L); L.to_csv(os.path.join(D.DADOS, "diss_regras.csv"), index=False)
for k, g in L.groupby(["pol", "op"]):
    print(k, "media %.3f mediana %.3f pior %.2f custo %.3f fracSIFT %.2f  p=%.3f" % (g.e.mean(), g.e.median(), g.e.max(), g.cu.mean(), g.sift.mean(), wilcoxon(g.e - g.s).pvalue if (g.e != g.s).any() else 1), g.groupby("teste").p.first().to_dict())
F = PO.falhas(W); W["faixa"] = pd.cut(W.voo_sobrep, [-1, .2, .3, .5, .7, 1])
t = pd.DataFrame(F, columns=[D.CURTO[d] for d in D.POOL]).groupby(W.faixa).mean().mul(100).round(1); t["n"] = W.groupby("faixa").size(); print(t.to_string())
