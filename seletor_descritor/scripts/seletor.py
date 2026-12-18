"""
Seletor de descritor por par: modelos de desempenho (um por descritor) +
politicas de decisao, avaliadas pelo replay da trajetoria.

Formulacao (selecao de algoritmos por instancia, Rice 1976): para cada par x,
escolher d* = argmin_d  ehat_d(x) + lambda * custo_d, onde ehat_d e o erro de
guinada previsto (log10) por um modelo de desempenho empirico treinado nas
rotas de treino. lambda define o compromisso precisao x custo.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402
from caracteristicas import GRUPOS  # noqa: E402

warnings.filterwarnings("ignore")
POOL = D.POOL
EPS = 0.01                    # graus; piso do alvo log10(|erro guinada| + EPS)


# ---------------------------------------------------------------- dados
def tabela_larga(pares: pd.DataFrame, carac: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por (CELULA, IMG) com caracteristicas e, por descritor,
    AY_d, YAW_d, DIST_d, INL_d, MAT_d, T_d; mais YAW_REAL, DIST_REAL."""
    p = pares.copy()
    p["AY"] = (p.YAW_EST - p.YAW_REAL).abs()
    w = p.pivot_table(index=["CELULA", "IMG"], columns="DESC",
                      values=["AY", "YAW_EST", "DIST_EST", "INLIERS", "MATCHES", "TEMPO(s)"])
    w.columns = [f"{a}|{b}" for a, b in w.columns]
    base = p[p.DESC == POOL[0]].set_index(["CELULA", "IMG"])[["YAW_REAL", "DIST_REAL"]]
    w = w.join(base).reset_index()
    return w.merge(carac, on=["CELULA", "IMG"], how="inner")


def rota_de(cid):
    return cid.split("/")[1]


# ---------------------------------------------------------------- modelos
class ModeloDesempenho:
    """Um regressor por descritor: x -> log10(|erro guinada| + EPS)."""

    def __init__(self, tipo="lgbm", feats=None, seed=0):
        self.tipo, self.seed = tipo, seed
        self.feats = feats or sum(GRUPOS.values(), [])

    def _novo(self):
        if self.tipo == "lgbm":
            import lightgbm as lgb
            return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                     min_child_samples=30, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, random_state=self.seed, verbose=-1)
        if self.tipo == "rf":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=300, min_samples_leaf=10, n_jobs=-1,
                                         random_state=self.seed)
        raise ValueError(self.tipo)

    def fit(self, W):
        X = W[self.feats].values
        Y = np.log10(W[[f"AY|{d}" for d in POOL]].values + EPS)
        if self.tipo == "mlp":
            from sklearn.neural_network import MLPRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import QuantileTransformer
            self.m = make_pipeline(
                QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                             max_iter=2000, random_state=self.seed))
            self.m.fit(X, Y)
        else:
            self.m = [self._novo().fit(X, Y[:, j]) for j in range(len(POOL))]
        return self

    def predict(self, W):
        X = W[self.feats].values
        if self.tipo == "mlp":
            return self.m.predict(X)
        return np.column_stack([m.predict(X) for m in self.m])


# ---------------------------------------------------------------- politicas
def custos(W):
    """Custo medio (s/par) de cada descritor, medido nos proprios runs."""
    return np.array([W[f"TEMPO(s)|{d}"].median() for d in POOL])


def escolher_modelo(pred, c, lam):
    return np.argmin(pred + lam * c[None, :], axis=1)


def escolher_cascata(W, a, b, theta):
    """Roda `a`; se INLIERS_a < theta, roda tambem `b` e usa `b`."""
    ia, ib = POOL.index(a), POOL.index(b)
    esc = W[f"INLIERS|{a}"].values < theta
    k = np.where(esc, ib, ia)
    return k, esc


def custo_por_par(k, c, extra=None):
    """Custo de cada par: descritor escolhido (+ descritor ja rodado na cascata)."""
    v = c[k].copy()
    if extra is not None:
        v = v + extra
    return v


# ---------------------------------------------------------------- avaliacao
_GT = {}


def gt(cid, cel=None):
    if cid not in _GT:
        c = (cel or {x["id"]: x for x in D.celulas()})[cid]
        _GT[cid] = D.ler_gt(c)
    return _GT[cid]


def erro_rel(Wc, k, cel=None):
    """Erro final relativo (%) do replay escolhendo o descritor k[i] em cada par."""
    lat, lon, proa = gt(Wc.CELULA.iloc[0], cel)
    ii = np.arange(len(k))
    Y = Wc[[f"YAW_EST|{d}" for d in POOL]].values[ii, k]
    Dd = Wc[[f"DIST_EST|{d}" for d in POOL]].values[ii, k]
    DR = Wc.DIST_REAL.values
    return 100 * D.replay(lat, lon, proa, Y, Dd, DR)[0] / DR.sum()


def erro_rel_fusao(Wc, cel=None):
    lat, lon, proa = gt(Wc.CELULA.iloc[0], cel)
    Y = np.median(Wc[[f"YAW_EST|{d}" for d in POOL]].values, 1)
    Dd = np.median(Wc[[f"DIST_EST|{d}" for d in POOL]].values, 1)
    DR = Wc.DIST_REAL.values
    return 100 * D.replay(lat, lon, proa, Y, Dd, DR)[0] / DR.sum()


def resumo(erros):
    e = np.asarray(erros)
    return dict(media=e.mean(), mediana=np.median(e), pior=e.max(), acima2=int((e > 2).sum()))
