"""
Experimento v2 (risco de falha), leave-one-route-out, dois cenarios de hardware:
  GPU: pool dos 6 descritores (neurais em GPU); barato = SuperPoint
  CPU: so ORB/AKAZE/SIFT (SuperPoint/LoFTR em CPU custam 6-7 s/quadro); barato = AKAZE
Parametros de decisao escolhidos so no treino (fora-da-dobra por celula).
Saida: dados/v2_loro_celulas.csv e resumo impresso.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
import seletor as S  # noqa: E402

warnings.filterwarnings("ignore")
CENARIOS = {
    "GPU": dict(sub=D.POOL, barato="SUPERPOINT_GPU"),
    "CPU": dict(sub=["ORB", "AKAZE", "SIFT"], barato="AKAZE"),
}
MODELOS = ["lgbm", "rf", "mlp"]


def carregar():
    P = pd.read_csv(os.path.join(D.DADOS, f"pares{D.SUF}.csv"))
    C = pd.read_csv(os.path.join(D.DADOS, "caracteristicas_pares.csv"))
    W = S.tabela_larga(P, C)
    W["ROTA"] = W.CELULA.map(S.rota_de)
    return W


def rodar_cenario(tr, te, cen, modelos=MODELOS, extra_tag="", verbose=True):
    """Ajusta todas as politicas em `tr` e avalia em `te`. Devolve linhas."""
    sub, barato = cen["sub"], cen["barato"]
    linhas = []
    fixos = {d: np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(d))]) for d in sub}
    sbs = min(fixos, key=fixos.get)
    ref = fixos[sbs]
    if verbose:
        print(f"  SBS treino = {sbs} ({ref:.3f}%)")

    def reg(nome, op, pol, p=None, info=""):
        for cid, e, cu, fr in PO.avaliar(te, pol, p):
            r = dict(politica=nome, op=op, celula=cid, erro=e, custo=cu, param=p, info=info)
            r.update({f"frac_{D.CURTO[d]}": fr[j] for j, d in enumerate(D.POOL)})
            linhas.append(r)

    for d in sub:
        reg(f"FIXO_{D.CURTO[d]}", "", PO.Fixo(d))
    reg("SBS", "", PO.Fixo(sbs), info=sbs)
    reg("VBS", "", PO.Oraculo(sub))
    reg("FUSAO_MEDIANA", "", PO.Fusao(sub))

    pols = [PO.Cascata(barato, sbs)] if barato != sbs else []
    for tipo in modelos:
        pols.append(PO.SeletorRisco(tipo, sub, "COMPLETO"))
        pols.append(PO.Hibrido(tipo, barato, sbs, "COMPLETO") if barato != sbs else None)
    # ablacoes de caracteristicas (so lgbm)
    pols += [PO.SeletorRisco("lgbm", sub, "LEVE"), PO.SeletorRisco("lgbm", sub, "IMG")]
    if barato != sbs:
        pols += [PO.Hibrido("lgbm", barato, sbs, "LEVE"), PO.Hibrido("lgbm", barato, sbs, "NENHUM")]
    for pol in [p for p in pols if p is not None]:
        pol.fit(tr)
        ops, _ = PO.ajustar(tr, pol, ref)
        for op, p in ops.items():
            reg(pol.nome, op, pol, p)
        if verbose:
            print(f"  {pol.nome}: {ops}")
    return linhas, sbs


def tabela(L):
    L = L.copy()
    L["nome"] = L.politica + np.where(L.op.fillna("") != "", "[" + L.op.fillna("") + "]", "")
    t = L.groupby(["cenario", "nome"]).agg(
        media=("erro", "mean"), mediana=("erro", "median"), pior=("erro", "max"),
        acima2=("erro", lambda e: int((e > 2).sum())), custo=("custo", "mean")).reset_index()
    out = []
    for cen, g in t.groupby("cenario"):
        sbs, vbs = g[g.nome == "SBS"].iloc[0], g[g.nome == "VBS"].iloc[0]
        g = g.copy()
        g["gap_fechado_media"] = 1 - (g.media - vbs.media) / (sbs.media - vbs.media)
        g["gap_fechado_mediana"] = 1 - (g.mediana - vbs.mediana) / (sbs.mediana - vbs.mediana)
        g["custo_rel_SBS"] = g.custo / sbs.custo
        out.append(g.sort_values("media"))
    return pd.concat(out)


def main():
    W = carregar()
    todas = []
    for nome_cen, cen in CENARIOS.items():
        for teste in ("URBANO", "FLORESTA"):
            tr = W[W.ROTA != teste].reset_index(drop=True)
            te = W[W.ROTA == teste].reset_index(drop=True)
            print(f"\n=== {nome_cen}: treino {tr.ROTA.iloc[0]} -> teste {teste}")
            linhas, sbs = rodar_cenario(tr, te, cen)
            for r in linhas:
                r.update(cenario=nome_cen, teste=teste)
            todas += linhas
    L = pd.DataFrame(todas)
    L.to_csv(os.path.join(D.DADOS, "v2_loro_celulas.csv"), index=False)
    T = tabela(L)
    T.to_csv(os.path.join(D.DADOS, "v2_loro_resumo.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
