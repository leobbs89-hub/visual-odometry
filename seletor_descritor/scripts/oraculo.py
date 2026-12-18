"""Analise de teto: SBS (melhor descritor unico), VBS (oraculo por par), mediana
(fusao) e aleatorio, por celula. Grava dados/oraculo_celulas.csv."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402

P = pd.read_csv(os.path.join(D.DADOS, "pares.csv"))
P["EYAW"] = P.YAW_EST - P.YAW_REAL
P["EDIST"] = P.DIST_EST - P.DIST_REAL
cel = {c["id"]: c for c in D.celulas()}
rng = np.random.default_rng(0)

linhas = []
for cid, df in P.groupby("CELULA", sort=False):
    lat, lon, proa = D.ler_gt(cel[cid])
    Y, Dd = D.matriz(df, "YAW_EST"), D.matriz(df, "DIST_EST")
    YR = D.matriz(df, "YAW_REAL").iloc[:, 0].values
    DR = D.matriz(df, "DIST_REAL").iloc[:, 0].values
    dist = DR.sum()
    r = dict(celula=cid)
    for d in Y.columns:
        r[d] = 100 * D.replay(lat, lon, proa, Y[d].values, Dd[d].values, DR)[0] / dist
    EY = (Y.values - YR[:, None])
    # oraculo de guinada: por par, o descritor de menor |erro de guinada|
    k = np.abs(EY).argmin(1)
    ii = np.arange(len(k))
    r["VBS_yaw"] = 100 * D.replay(lat, lon, proa, Y.values[ii, k], Dd.values[ii, k], DR)[0] / dist
    # mediana entre descritores (fusao, custa rodar todos)
    r["MEDIANA"] = 100 * D.replay(lat, lon, proa, np.median(Y.values, 1),
                                  np.median(Dd.values, 1), DR)[0] / dist
    ka = rng.integers(0, Y.shape[1], len(k))
    r["ALEAT"] = 100 * D.replay(lat, lon, proa, Y.values[ii, ka], Dd.values[ii, ka], DR)[0] / dist
    for j, d in enumerate(Y.columns):
        r[f"freqVBS_{d}"] = float((k == j).mean())
    r["n_pares"] = len(k)
    linhas.append(r)
    print(cid, " ".join(f"{D.CURTO.get(x, x)}={r[x]:.2f}" for x in list(Y.columns) + ["VBS_yaw", "MEDIANA"]))

O = pd.DataFrame(linhas)
O.to_csv(os.path.join(D.DADOS, "oraculo_celulas.csv"), index=False)
