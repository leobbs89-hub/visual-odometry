"""
Extensoes v3 (desenhadas DEPOIS de ver as falhas da v2 nas rotas novas; por isso
validadas primeiro no leave-one-route-out e confirmadas em rotas ainda nao vistas):

  HibridoFusao: roda o barato; se P(falha) > alpha, roda tambem dois robustos e
                usa a MEDIANA das tres guinadas/distancias (mistura de especialistas
                com gating duro; imune a um outlier isolado).
  Abstencao(base, s_min): se a sobreposicao a priori do plano de voo < s_min, nao
                estima o par: mantem a proa (guinada 0) e usa o passo do plano
                (velocidade x intervalo). No dataset a velocidade e constante, logo
                o passo do plano = DIST_REAL. Custo: so as caracteristicas.
"""
from __future__ import annotations

import numpy as np

import dados as D
import politicas as PO
import seletor as S

POOL = D.POOL


def _cols(W, pref):
    return W[[f"{pref}|{d}" for d in POOL]].values


def estimar(pol, W, p, P=None):
    """(yaw, dist, roda) por par para qualquer politica."""
    if hasattr(pol, "estimar"):
        return pol.estimar(W, p, P)
    k, roda = pol.escolher(W, p, P) if P is not None else pol.escolher(W, p)
    ii = np.arange(len(W))
    return _cols(W, "YAW_EST")[ii, k], _cols(W, "DIST_EST")[ii, k], roda


class HibridoFusao(PO.Hibrido):
    def __init__(self, tipo, barato, robustos, carac="LEVE"):
        super().__init__(tipo, barato, robustos[0], carac)
        self.rob = [POOL.index(d) for d in robustos]
        self.nome = f"HIBFUS_{tipo.upper()}_{carac}_{D.CURTO[barato]}>med({','.join(D.CURTO[d] for d in [barato] + list(robustos))})"

    def estimar(self, W, alpha, P=None):
        P = self.probas(W) if P is None else P
        esc = P > alpha
        idx = [self.a] + self.rob
        Y, Dd = _cols(W, "YAW_EST"), _cols(W, "DIST_EST")
        yaw = np.where(esc, np.median(Y[:, idx], 1), Y[:, self.a])
        dist = np.where(esc, np.median(Dd[:, idx], 1), Dd[:, self.a])
        roda = np.zeros((len(W), len(POOL)), bool)
        roda[:, self.a] = True
        for j in self.rob:
            roda[esc, j] = True
        return yaw, dist, roda


class Abstencao:
    """Envolve uma politica ja ajustada; parametro = s_min."""

    def __init__(self, base, p_base, P_oof=None):
        self.base, self.p_base, self.P_oof_base = base, p_base, P_oof
        self.nome = f"{base.nome}+ABST"
        self.carac = base.carac
        self.params = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    def estimar(self, W, s_min, P=None):
        yaw, dist, roda = estimar(self.base, W, self.p_base, P)
        ab = W.voo_sobrep.values < s_min
        yaw = np.where(ab, 0.0, yaw)
        dist = np.where(ab, W.DIST_REAL.values, dist)
        roda = roda.copy()
        roda[ab] = False
        return yaw, dist, roda


def avaliar(W, pol, p, P_full=None):
    out = []
    for cid, Wc in W.groupby("CELULA", sort=False):
        P = None if P_full is None else P_full[Wc.index]
        yaw, dist, roda = estimar(pol, Wc, p, P)
        lat, lon, proa = S.gt(cid)
        DR = Wc.DIST_REAL.values
        e = 100 * D.replay(lat, lon, proa, yaw, dist, DR)[0] / DR.sum()
        out.append((cid, e, float(PO.custo_pares(Wc, roda, pol.carac).mean())))
    return out


def ajustar(tr, pol, ref_erro, P_oof=None):
    curva = []
    for p in pol.params:
        r = avaliar(tr, pol, p, P_oof)
        curva.append((p, np.mean([x[1] for x in r]), np.mean([x[2] for x in r])))
    prec = min(curva, key=lambda t: (round(t[1], 4), t[2]))
    ok = [t for t in curva if t[1] <= 1.05 * ref_erro]
    eco = min(ok, key=lambda t: t[2]) if ok else prec
    return {"precisao": prec[0], "economico": eco[0]}, curva
