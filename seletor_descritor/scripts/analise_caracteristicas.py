"""
Quais caracteristicas definem o descritor? (dados de treino FLORESTA+URBANO)
 1) Spearman caracteristica x log|erro guinada| por descritor
 2) AUC leave-one-route-out da previsao de FALHA por descritor, por familia de
    caracteristicas (IMG, PAR, VOO, LEVE=PAR+VOO, COMPLETO, INLIERS do proprio descritor)
 3) importancia por permutacao (queda de AUC) do modelo COMPLETO, no teste
 4) arvore de decisao rasa para a falha do SuperPoint e do AKAZE (interpretavel)
Saidas em dados/carac_*.csv e dados/arvore_*.txt
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, os.path.dirname(__file__))
import avaliar_v2 as A  # noqa: E402
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
from caracteristicas import GRUPOS  # noqa: E402

warnings.filterwarnings("ignore")
W = A.carregar()
F = PO.falhas(W)
TODAS = GRUPOS["IMG"] + GRUPOS["PAR"] + GRUPOS["VOO"]

# 1) Spearman
rows = []
for f in TODAS:
    r = {"caracteristica": f}
    for j, d in enumerate(D.POOL):
        r[D.CURTO[d]] = spearmanr(W[f], np.log10(W[f"AY|{d}"] + 0.01)).correlation
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(D.DADOS, "carac_spearman.csv"), index=False)

# 2) AUC LORO por familia
fam = {"IMG": GRUPOS["IMG"], "PAR": GRUPOS["PAR"], "VOO": GRUPOS["VOO"],
       "LEVE": GRUPOS["PAR"] + GRUPOS["VOO"], "COMPLETO": TODAS}
rows, imps = [], []
for j, d in enumerate(D.POOL):
    for nome, cols in list(fam.items()) + [("INLIERS", None), ("LEVE+INLIERS", "x")]:
        aucs = []
        for teste in ("URBANO", "FLORESTA"):
            tr, te = W.ROTA != teste, W.ROTA == teste
            if cols is None:
                Xtr, Xte = PO.feats_posteriori(W[tr], d), PO.feats_posteriori(W[te], d)
            elif cols == "x":
                Xtr = np.column_stack([W[tr][fam["LEVE"]].values, PO.feats_posteriori(W[tr], d)])
                Xte = np.column_stack([W[te][fam["LEVE"]].values, PO.feats_posteriori(W[te], d)])
            else:
                Xtr, Xte = W[tr][cols].values, W[te][cols].values
            y_tr, y_te = F[tr.values, j], F[te.values, j]
            if y_te.sum() < 5 or y_tr.sum() < 5:
                continue
            m = PO._clf("lgbm").fit(Xtr, y_tr)
            aucs.append(roc_auc_score(y_te, m.predict_proba(Xte)[:, 1]))
            if nome == "COMPLETO":
                pi = permutation_importance(m, Xte, y_te, scoring="roc_auc", n_repeats=5, random_state=0)
                for k, f in enumerate(cols):
                    imps.append(dict(desc=D.CURTO[d], teste=teste, caracteristica=f,
                                     queda_auc=pi.importances_mean[k]))
        rows.append(dict(desc=D.CURTO[d], familia=nome, auc=np.mean(aucs) if aucs else np.nan,
                         taxa_falha=F[:, j].mean()))
        print(D.CURTO[d], nome, round(rows[-1]["auc"], 3))
pd.DataFrame(rows).to_csv(os.path.join(D.DADOS, "carac_auc.csv"), index=False)
pd.DataFrame(imps).to_csv(os.path.join(D.DADOS, "carac_importancia.csv"), index=False)

# 4) arvores rasas (todo o treino; so para interpretacao)
for d in ("SUPERPOINT_GPU", "AKAZE", "SIFT"):
    j = D.POOL.index(d)
    X = np.column_stack([W[TODAS].values, PO.feats_posteriori(W, d)])
    nomes = TODAS + [f"log_inliers_{D.CURTO[d]}", f"log_matches_{D.CURTO[d]}", f"razao_inl_{D.CURTO[d]}"]
    t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, class_weight="balanced",
                               random_state=0).fit(X, F[:, j])
    with open(os.path.join(D.DADOS, f"arvore_{D.CURTO[d]}.txt"), "w", encoding="utf-8") as fh:
        fh.write(export_text(t, feature_names=nomes, decimals=3))
    print(export_text(t, feature_names=nomes, decimals=3))
