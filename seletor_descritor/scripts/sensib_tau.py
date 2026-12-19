import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
import avaliar_v2 as A, dados as D, politicas as PO
from caracteristicas import GRUPOS
warnings.filterwarnings("ignore")
W = A.carregar(); R = W.ROTA.values
for tau in (.1, .2, .5, 1.0):
    PO.TAU = tau; F = PO.falhas(W); out = {}
    for nome in ("textura", "plano", "inliers"):
        for j, d in enumerate(D.POOL):
            X = PO.feats_posteriori(W, d) if nome == "inliers" else W[GRUPOS["IMG" if nome == "textura" else "VOO"]].values
            a = []
            for r in ("FLORESTA", "URBANO"):
                t = R == r
                if min(F[t, j].sum(), F[~t, j].sum()) < 8: continue
                a.append(roc_auc_score(F[t, j], PO._proba(PO._fit_clf("lgbm", X[~t], F[~t, j]), X[t])))
            out.setdefault(nome, {})[D.CURTO[d]] = round(np.mean(a), 2) if a else None
    print(tau, F.mean(0).round(3)); print(pd.DataFrame(out).T.to_string())
