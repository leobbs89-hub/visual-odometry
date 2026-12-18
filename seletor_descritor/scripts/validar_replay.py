"""Confere que o replay offline reproduz o ERRO_ACUM gravado pelo pipeline e
consolida todos os pares em dados/pares.csv (par x descritor)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402

linhas, tudo = [], []
for c in D.celulas():
    df = D.carregar_celula(c)
    if df is None:
        print(f"[falta] {c['id']}")
        continue
    lat, lon, proa = D.ler_gt(c)
    for tag, d in df.groupby("DESC"):
        d = d.sort_values("IMG")
        e, *_ = D.replay(lat, lon, proa, d.YAW_EST.values, d.DIST_EST.values,
                         d.DIST_REAL.values, d.YAW_FILTRADO.values)
        gravado = float(d["ERRO_ACUM(m)"].iloc[-1])
        linhas.append(dict(celula=c["id"], desc=tag, n=len(d), gravado=gravado, replay=e,
                           dif=e - gravado, dist=d.DIST_REAL.sum()))
    df["fonte"], df["rota"], df["sub"] = c["fonte"], c["rota"], c["sub"]
    tudo.append(df)

v = pd.DataFrame(linhas)
v.to_csv(os.path.join(D.DADOS, f"validacao_replay{D.SUF}.csv"), index=False)
print(v.groupby(v.celula.str.split("/").str[0]).dif.agg(["count", lambda s: s.abs().max()]))
print("max |dif| (m):", v.dif.abs().max())
pd.concat(tudo, ignore_index=True).to_csv(os.path.join(D.DADOS, f"pares{D.SUF}.csv"), index=False)
print("pares.csv:", sum(len(t) for t in tudo), "linhas")
