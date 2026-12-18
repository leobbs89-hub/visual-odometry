"""
Experimento v4: hibrido com mais descritores, leave-one-route-out.
Agora com 56 sequencias (ALTITUDE do URBANO incluida).
Saida: dados/v4_loro_celulas.csv, dados/v4_loro_resumo.csv
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
import politicas_v4 as P4  # noqa: E402
from avaliar_v2 import carregar, tabela  # noqa: E402

warnings.filterwarnings("ignore")
SP, AK, SI, OR, LO, MF = "SUPERPOINT_GPU", "AKAZE", "SIFT", "ORB", "LOFTR_GPU", "MATCHFORMER_GPU"

CENARIOS = {
    "GPU": dict(sub=D.POOL, pols=lambda: [
        P4.HibridoAlvo("lgbm", SP, SI), P4.HibridoAlvo("lgbm", SP, AK),
        P4.HibridoAlvo("lgbm", SP, LO), P4.HibridoAlvo("lgbm", SP, MF),
        P4.HibridoAlvo("lgbm", AK, SI), P4.HibridoAlvo("lgbm", LO, SI),
        P4.HibridoMelhorAlvo("lgbm", SP, [AK, SI, LO, MF]),
        P4.Cascata3("lgbm", SP, AK, SI), P4.Cascata3("lgbm", SP, LO, SI),
        P4.Cascata3("lgbm", SP, SI, LO),
        P4.Consenso("lgbm", SP, AK, SI), P4.Consenso("lgbm", SP, LO, SI),
    ]),
    "CPU": dict(sub=[OR, AK, SI], pols=lambda: [
        P4.HibridoAlvo("lgbm", AK, SI), P4.HibridoAlvo("lgbm", OR, SI),
        P4.HibridoAlvo("lgbm", OR, AK),
        P4.HibridoMelhorAlvo("lgbm", OR, [AK, SI]),
        P4.Cascata3("lgbm", OR, AK, SI),
        P4.Consenso("lgbm", AK, OR, SI), P4.Consenso("lgbm", OR, AK, SI),
    ]),
}

if D.POOL8:   # 8 descritores: so o cenario GPU, com ALIKED/DISK como barato ou alvo
    AL, DI = "ALIKED_GPU", "DISK_GPU"
    CENARIOS = {"GPU8": dict(sub=D.POOL, pols=lambda: [
        P4.HibridoAlvo("lgbm", SP, SI), P4.HibridoAlvo("lgbm", SP, AL),
        P4.HibridoAlvo("lgbm", SP, DI), P4.HibridoAlvo("lgbm", AL, SI),
        P4.HibridoAlvo("lgbm", DI, SI), P4.HibridoAlvo("lgbm", AL, DI),
        P4.HibridoAlvo("lgbm", SP, LO),
        P4.HibridoMelhorAlvo("lgbm", SP, [SI, AL, DI]),
        P4.Cascata3("lgbm", SP, AL, SI), P4.Cascata3("lgbm", AL, DI, SI),
        P4.Consenso("lgbm", SP, AL, SI), P4.Consenso("lgbm", AL, SP, SI),
    ])}


def rodar(tr, te, cen):
    linhas = []
    fixos = {d: np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(d))]) for d in cen["sub"]}
    sbs = min(fixos, key=fixos.get)

    def reg(nome, op, pol, p=None):
        for cid, e, cu, fr in PO.avaliar(te, pol, p):
            r = dict(politica=nome, op=op, celula=cid, erro=e, custo=cu, param=str(p))
            r.update({f"frac_{D.CURTO[d]}": fr[j] for j, d in enumerate(D.POOL)})
            linhas.append(r)

    for d in cen["sub"]:
        reg(f"FIXO_{D.CURTO[d]}", "", PO.Fixo(d))
    reg("SBS", "", PO.Fixo(sbs))
    reg("VBS", "", PO.Oraculo(cen["sub"]))
    for pol in cen["pols"]():
        t = time.time()
        pol.fit(tr)
        ops, _ = PO.ajustar(tr, pol, fixos[sbs])
        for op, p in ops.items():
            reg(pol.nome, op, pol, p)
        print(f"  {pol.nome}: {ops} ({time.time()-t:.0f}s)", flush=True)
    return linhas, sbs


def main():
    W = carregar()
    print("sequencias:", W.CELULA.nunique(), W.groupby("ROTA").CELULA.nunique().to_dict())
    todas = []
    for nc, cen in CENARIOS.items():
        for teste in ("URBANO", "FLORESTA"):
            tr = W[W.ROTA != teste].reset_index(drop=True)
            te = W[W.ROTA == teste].reset_index(drop=True)
            print(f"\n=== {nc}: teste {teste}", flush=True)
            L, sbs = rodar(tr, te, cen)
            print(f"  SBS treino = {sbs}")
            for r in L:
                r.update(cenario=nc, teste=teste)
            todas += L
    L = pd.DataFrame(todas)
    L.to_csv(os.path.join(D.DADOS, f"v4_loro_celulas{D.SUF}.csv"), index=False)
    T = tabela(L)
    T.to_csv(os.path.join(D.DADOS, f"v4_loro_resumo{D.SUF}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
