"""
Politicas v4: o hibrido com mais de dois descritores (2026-12-18).

Todas partem do hibrido v2 (roda o barato, classificador preve a falha dele,
escala se P > alpha) e mudam UMA coisa:

  HibridoAlvo(barato, alvo)       escala para outro descritor que nao o SIFT
  HibridoMelhorAlvo(barato, cands) escala para o candidato de menor P(falha)
                                  prevista (um classificador por candidato,
                                  com as caracteristicas + inliers do barato)
  Cascata3(a, b, c)               tres niveis: a -> b -> c, um classificador
                                  por nivel (o do nivel 2 ve inliers de a e b)
  Consenso(a, b, alvo)            roda a e b sempre; o classificador ve tambem
                                  a discordancia de guinada/distancia entre
                                  eles; se P(falha de a) > alpha, escala.

Avaliacao e custo identicos a politicas.py (mesmo TAU, mesmas caracteristicas LEVE).
"""
from __future__ import annotations

import itertools

import numpy as np

import dados as D
import politicas as PO

POOL = D.POOL
J = {d: POOL.index(d) for d in POOL}
ALFAS = list(np.r_[0.02, 0.05, np.linspace(0.1, 0.9, 17)])


def _post(W, d):
    return PO.feats_posteriori(W, d)


def _base(W, carac):
    cols = PO.FEATS[carac]
    return W[cols].values if cols else np.empty((len(W), 0))


def _oof(tipo, X, y, g):
    P = np.zeros(len(y))
    for f in np.unique(g):
        P[g == f] = PO._proba(PO._fit_clf(tipo, X[g != f], y[g != f]), X[g == f])
    return P


def _roda(n, *pares):
    r = np.zeros((n, len(POOL)), bool)
    for j, mask in pares:
        r[mask, j] = True
    return r


class HibridoAlvo(PO.Hibrido):
    """= Hibrido v2 com alvo livre (so muda o nome, para a tabela)."""

    def __init__(self, tipo, barato, alvo, carac="LEVE"):
        super().__init__(tipo, barato, alvo, carac)
        self.nome = f"H2_{D.CURTO[barato]}>{D.CURTO[alvo]}"
        self.params = ALFAS


class HibridoMelhorAlvo(PO.Politica):
    def __init__(self, tipo, barato, cands, carac="LEVE"):
        self.tipo, self.carac, self.barato = tipo, carac, barato
        self.a = J[barato]
        self.cands = [J[c] for c in cands]
        self.nome = f"H_MELHOR_{D.CURTO[barato]}>{{{','.join(D.CURTO[c] for c in cands)}}}"
        self.params = ALFAS

    def _X(self, W):
        return np.column_stack([_base(W, self.carac), _post(W, self.barato)])

    def fit(self, tr):
        X, F, g = self._X(tr), PO.falhas(tr), PO.grupos_oof(tr)
        cols = [self.a] + self.cands
        self.P_oof = np.column_stack([_oof(self.tipo, X, F[:, j], g) for j in cols])
        self.m = [PO._fit_clf(self.tipo, X, F[:, j]) for j in cols]
        return self

    def probas(self, W):
        X = self._X(W)
        return np.column_stack([PO._proba(m, X) for m in self.m])

    def escolher(self, W, alpha, P=None):
        P = self.probas(W) if P is None else P
        esc = P[:, 0] > alpha
        alvo = np.array(self.cands)[P[:, 1:].argmin(1)]
        k = np.where(esc, alvo, self.a)
        roda = _roda(len(W), (self.a, slice(None)))
        roda[np.where(esc)[0], alvo[esc]] = True
        return k, roda


class Cascata3(PO.Politica):
    def __init__(self, tipo, a, b, c, carac="LEVE"):
        self.tipo, self.carac = tipo, carac
        self.da, self.db = a, b
        self.a, self.b, self.c = J[a], J[b], J[c]
        self.nome = f"C3_{D.CURTO[a]}>{D.CURTO[b]}>{D.CURTO[c]}"
        g = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        self.params = list(itertools.product(g, g))

    def _X1(self, W):
        return np.column_stack([_base(W, self.carac), _post(W, self.da)])

    def _X2(self, W):
        return np.column_stack([_base(W, self.carac), _post(W, self.da), _post(W, self.db)])

    def fit(self, tr):
        F, g = PO.falhas(tr), PO.grupos_oof(tr)
        self.P_oof = np.column_stack([_oof(self.tipo, self._X1(tr), F[:, self.a], g),
                                      _oof(self.tipo, self._X2(tr), F[:, self.b], g)])
        self.m1 = PO._fit_clf(self.tipo, self._X1(tr), F[:, self.a])
        self.m2 = PO._fit_clf(self.tipo, self._X2(tr), F[:, self.b])
        return self

    def probas(self, W):
        return np.column_stack([PO._proba(self.m1, self._X1(W)), PO._proba(self.m2, self._X2(W))])

    def escolher(self, W, p, P=None):
        a1, a2 = p
        P = self.probas(W) if P is None else P
        e1 = P[:, 0] > a1
        e2 = e1 & (P[:, 1] > a2)
        k = np.where(e2, self.c, np.where(e1, self.b, self.a))
        roda = _roda(len(W), (self.a, slice(None)), (self.b, e1), (self.c, e2))
        return k, roda


class Consenso(PO.Politica):
    def __init__(self, tipo, a, b, alvo, carac="LEVE"):
        self.tipo, self.carac = tipo, carac
        self.da, self.db = a, b
        self.a, self.b, self.alvo = J[a], J[b], J[alvo]
        self.nome = f"CONS_{D.CURTO[a]}+{D.CURTO[b]}>{D.CURTO[alvo]}"
        self.params = ALFAS

    def _X(self, W):
        dy = np.abs(((W[f"YAW_EST|{self.da}"] - W[f"YAW_EST|{self.db}"]).values + 180) % 360 - 180)
        da, db = W[f"DIST_EST|{self.da}"].values, W[f"DIST_EST|{self.db}"].values
        dd = np.abs(da - db) / np.maximum(np.maximum(da, db), 1.0)
        return np.column_stack([_base(W, self.carac), _post(W, self.da), _post(W, self.db),
                                np.log1p(dy * 100), dd])

    def fit(self, tr):
        y, g = PO.falhas(tr)[:, self.a], PO.grupos_oof(tr)
        self.P_oof = _oof(self.tipo, self._X(tr), y, g)
        self.m = PO._fit_clf(self.tipo, self._X(tr), y)
        return self

    def probas(self, W):
        return PO._proba(self.m, self._X(W))

    def escolher(self, W, alpha, P=None):
        P = self.probas(W) if P is None else P
        esc = P > alpha
        k = np.where(esc, self.alvo, self.a)
        roda = _roda(len(W), (self.a, slice(None)), (self.b, slice(None)), (self.alvo, esc))
        return k, roda
