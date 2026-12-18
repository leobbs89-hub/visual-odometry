"""
Politicas de escolha de descritor por par (v2: formulacao por risco de falha).

Rotulo de falha do descritor d no par i (relativo, remove o ruido comum do GT):
    F[i,d] = |eyaw[i,d]| - min_d' |eyaw[i,d']|  >  TAU
Toda politica devolve, por par, o descritor usado (k) e a matriz booleana dos
descritores que precisaram RODAR (para o custo: a cascata roda o barato e,
se escalar, tambem o robusto).

Custo de um par = soma do TEMPO(s) medido de cada descritor rodado, + 50 % do
tempo quando o descritor nao rodou no par anterior e reaproveita deteccao do
quadro anterior (ORB/AKAZE/SIFT/SuperPoint: ao trocar, e preciso detectar nos
dois quadros), + custo das caracteristicas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import dados as D
import seletor as S
from caracteristicas import GRUPOS

POOL = D.POOL
TAU = 0.2
REUSA = np.array([d in ("ORB", "AKAZE", "SIFT", "SUPERPOINT_GPU") for d in POOL])
CUSTO_CARAC = {"COMPLETO": 0.063, "LEVE": 0.002, "NENHUM": 0.0}
FEATS = {"COMPLETO": GRUPOS["IMG"] + GRUPOS["PAR"] + GRUPOS["VOO"],
         "LEVE": GRUPOS["PAR"] + GRUPOS["VOO"],
         "IMG": GRUPOS["IMG"], "NENHUM": []}


def falhas(W):
    A = W[[f"AY|{d}" for d in POOL]].values
    return (A - A.min(1, keepdims=True)) > TAU


def custo_pares(W, roda, conj_carac="NENHUM"):
    T = W[[f"TEMPO(s)|{d}" for d in POOL]].values
    ant = np.vstack([np.zeros((1, len(POOL)), bool), roda[:-1]])
    troca = roda & ~ant & REUSA[None, :]
    return (T * roda).sum(1) + 0.5 * (T * troca).sum(1) + CUSTO_CARAC.get(conj_carac, 0.063)


def _clf(tipo, seed=0):
    if tipo == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=30, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=seed, verbose=-1)
    if tipo == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1,
                                      random_state=seed)
    if tipo == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import QuantileTransformer
        return make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                             MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                           early_stopping=True, max_iter=2000, random_state=seed))
    raise ValueError(tipo)


def _proba(m, X):
    if m is None:
        return np.zeros(len(X))
    if isinstance(m, float):
        return np.full(len(X), m)
    return m.predict_proba(X)[:, 1]


def _fit_clf(tipo, X, y):
    if y.mean() in (0.0, 1.0):
        return float(y.mean())
    return _clf(tipo).fit(X, y)


def feats_posteriori(W, d):
    inl = W[f"INLIERS|{d}"].values.astype(float)
    mat = W[f"MATCHES|{d}"].values.astype(float)
    return np.column_stack([np.log1p(inl), np.log1p(mat), inl / np.maximum(mat, 1)])


def grupos_oof(W, nfold=5):
    cel = W.CELULA.unique().copy()
    np.random.default_rng(0).shuffle(cel)
    mapa = {c: i % nfold for i, c in enumerate(cel)}
    return W.CELULA.map(mapa).values


# ------------------------------------------------------------------ politicas
class Politica:
    nome = "?"
    carac = "NENHUM"
    params = [None]

    def fit(self, tr):
        return self

    def escolher(self, W, p):
        raise NotImplementedError

    def aplicar(self, W, p=None):
        k, roda = self.escolher(W, p)
        return k, custo_pares(W, roda, self.carac)


class Fixo(Politica):
    def __init__(self, d):
        self.j, self.nome = POOL.index(d), f"FIXO_{D.CURTO[d]}"

    def escolher(self, W, p):
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[:, self.j] = True
        return np.full(len(W), self.j), roda


class Oraculo(Politica):
    nome = "VBS"

    def __init__(self, sub):
        self.sub = np.array([POOL.index(d) for d in sub])

    def escolher(self, W, p):
        A = W[[f"AY|{d}" for d in POOL]].values[:, self.sub]
        k = self.sub[A.argmin(1)]
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[np.arange(len(W)), k] = True
        return k, roda


class Cascata(Politica):
    """Roda `barato`; escala para `robusto` se INLIERS_barato < theta."""

    def __init__(self, barato, robusto):
        self.a, self.b = POOL.index(barato), POOL.index(robusto)
        self.nome = f"CASCATA_INL_{D.CURTO[barato]}>{D.CURTO[robusto]}"
        self.barato = barato

    def fit(self, tr):
        self.params = list(np.unique(np.quantile(tr[f"INLIERS|{self.barato}"], np.linspace(0, 1, 41))))
        return self

    def escolher(self, W, th):
        esc = W[f"INLIERS|{self.barato}"].values < th
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[:, self.a] = True
        roda[esc, self.b] = True
        return np.where(esc, self.b, self.a), roda


class SeletorRisco(Politica):
    """A priori: P(falha_d | caracteristicas) por descritor do subconjunto;
    usa o mais barato com P < alpha (senao o de menor P)."""

    def __init__(self, tipo, sub, carac="COMPLETO"):
        self.tipo, self.carac = tipo, carac
        self.sub = [POOL.index(d) for d in sub]
        self.nome = f"SELETOR_{tipo.upper()}_{carac}"
        self.params = list(np.r_[0.02, 0.05, np.linspace(0.1, 0.6, 11)])

    def _fit(self, tr):
        X, F = tr[FEATS[self.carac]].values, falhas(tr)
        return {j: _fit_clf(self.tipo, X, F[:, j]) for j in self.sub}

    def fit(self, tr):
        self.ordem = sorted(self.sub, key=lambda j: tr[f"TEMPO(s)|{POOL[j]}"].median())
        g = grupos_oof(tr)
        self.P_oof = np.zeros((len(tr), len(POOL)))
        for f in np.unique(g):
            ms = self._fit(tr[g != f])
            X = tr[g == f][FEATS[self.carac]].values
            for j in self.sub:
                self.P_oof[g == f, j] = _proba(ms[j], X)
        self.m = self._fit(tr)
        return self

    def probas(self, W):
        P = np.ones((len(W), len(POOL)))
        X = W[FEATS[self.carac]].values
        for j in self.sub:
            P[:, j] = _proba(self.m[j], X)
        return P

    def escolher(self, W, alpha, P=None):
        P = self.probas(W) if P is None else P
        k = np.array(self.sub)[P[:, self.sub].argmin(1)]
        for j in reversed(self.ordem):          # o mais barato que passa vence
            k = np.where(P[:, j] < alpha, j, k)
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[np.arange(len(W)), k] = True
        return k, roda


class Hibrido(Politica):
    """Roda o barato; P(falha_barato | caracteristicas + inliers/matches do barato);
    escala para o robusto se P > alpha."""

    def __init__(self, tipo, barato, robusto, carac="COMPLETO"):
        self.tipo, self.carac = tipo, carac
        self.a, self.b, self.barato = POOL.index(barato), POOL.index(robusto), barato
        self.nome = f"HIBRIDO_{tipo.upper()}_{carac}_{D.CURTO[barato]}>{D.CURTO[robusto]}"
        self.params = list(np.r_[0.02, 0.05, np.linspace(0.1, 0.9, 17)])

    def _X(self, W):
        return np.column_stack([W[FEATS[self.carac]].values, feats_posteriori(W, self.barato)]) \
            if FEATS[self.carac] else feats_posteriori(W, self.barato)

    def fit(self, tr):
        y = falhas(tr)[:, self.a]
        X = self._X(tr)
        g = grupos_oof(tr)
        self.P_oof = np.zeros(len(tr))
        for f in np.unique(g):
            self.P_oof[g == f] = _proba(_fit_clf(self.tipo, X[g != f], y[g != f]), X[g == f])
        self.m = _fit_clf(self.tipo, X, y)
        return self

    def probas(self, W):
        return _proba(self.m, self._X(W))

    def escolher(self, W, alpha, P=None):
        P = self.probas(W) if P is None else P
        esc = P > alpha
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[:, self.a] = True
        roda[esc, self.b] = True
        return np.where(esc, self.b, self.a), roda


class Fusao(Politica):
    nome = "FUSAO_MEDIANA"

    def __init__(self, sub):
        self.sub = [POOL.index(d) for d in sub]


# ------------------------------------------------------------------ avaliacao
def avaliar(W, pol, p=None, P_override=None):
    """[(celula, erro_rel_%, custo_medio_s, frac_escolha por descritor)]"""
    out = []
    for cid, Wc in W.groupby("CELULA", sort=False):
        if isinstance(pol, Fusao):
            Y = np.median(Wc[[f"YAW_EST|{POOL[j]}" for j in pol.sub]].values, 1)
            Dd = np.median(Wc[[f"DIST_EST|{POOL[j]}" for j in pol.sub]].values, 1)
            lat, lon, proa = S.gt(cid)
            e = 100 * D.replay(lat, lon, proa, Y, Dd, Wc.DIST_REAL.values)[0] / Wc.DIST_REAL.sum()
            roda = np.zeros((len(Wc), len(POOL)), bool)
            roda[:, pol.sub] = True
            out.append((cid, e, float(custo_pares(Wc, roda).mean()), np.zeros(len(POOL))))
            continue
        if P_override is not None:
            k, roda = pol.escolher(Wc, p, P_override[Wc.index])
            cp = custo_pares(Wc, roda, pol.carac)
        else:
            k, cp = pol.aplicar(Wc, p)
        out.append((cid, S.erro_rel(Wc, k), float(cp.mean()),
                    np.bincount(k, minlength=len(POOL)) / len(k)))
    return out


def ajustar(tr, pol, ref_erro):
    """Escolhe o parametro no TREINO (predicoes fora-da-dobra quando ha modelo).
    Devolve {'precisao': p, 'economico': p} e a curva."""
    curva = []
    for p in pol.params:
        Po = getattr(pol, "P_oof", None)
        r = avaliar(tr, pol, p, Po)
        curva.append((p, np.mean([x[1] for x in r]), np.mean([x[2] for x in r])))
    prec = min(curva, key=lambda t: (round(t[1], 4), t[2]))
    ok = [t for t in curva if t[1] <= 1.05 * ref_erro]
    eco = min(ok, key=lambda t: t[2]) if ok else prec
    return {"precisao": prec[0], "economico": eco[0]}, curva
