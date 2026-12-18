"""
v3: hibrido com escalonamento para fusao (mediana de 3) e abstencao por
sobreposicao a priori. Avalia (1) leave-one-route-out e (2) rotas novas.
  python avaliar_v3.py loro   -> dados/v3_loro_celulas.csv
  python avaliar_v3.py novas  -> dados/v3_novas_celulas.csv  (usa as rotas de avaliar_rotas_novas.NOVAS)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import avaliar_v2 as A  # noqa: E402
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
import politicas_v3 as P3  # noqa: E402
import seletor as S  # noqa: E402

warnings.filterwarnings("ignore")
ROBUSTOS = {"GPU": ["SIFT", "MATCHFORMER_GPU"], "CPU": ["SIFT", "ORB"]}


def rodar(tr, te, nome_cen, verbose=True):
    cen = A.CENARIOS[nome_cen]
    sub, barato = cen["sub"], cen["barato"]
    fixos = {d: np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(d))]) for d in sub}
    sbs = min(fixos, key=fixos.get)
    ref = fixos[sbs]
    linhas = []

    def reg(pol, op, p, info=""):
        for cid, e, cu in P3.avaliar(te, pol, p):
            linhas.append(dict(cenario=nome_cen, politica=pol.nome, op=op, celula=cid,
                               erro=e, custo=cu, param=p, info=info))

    for d in sub:
        reg(PO.Fixo(d), "", None)
    sbs_pol = PO.Fixo(sbs)
    sbs_pol.nome = "SBS"
    reg(sbs_pol, "", None, sbs)
    reg(PO.Oraculo(sub), "", None)

    bases = [PO.Hibrido("lgbm", barato, sbs, "LEVE"), PO.Hibrido("lgbm", barato, sbs, "NENHUM"),
             P3.HibridoFusao("lgbm", barato, ROBUSTOS[nome_cen], "LEVE"),
             P3.HibridoFusao("lgbm", barato, ROBUSTOS[nome_cen], "NENHUM")]
    ajustadas = [(sbs_pol, None, None)]
    for pol in bases:
        pol.fit(tr)
        ops, _ = P3.ajustar(tr, pol, ref, pol.P_oof)
        for op, p in ops.items():
            reg(pol, op, p)
        ajustadas.append((pol, ops["precisao"], pol.P_oof))
        if verbose:
            print(f"  {pol.nome}: {ops}")
    for base, pb, poof in ajustadas:
        ab = P3.Abstencao(base, pb)
        ops, curva = P3.ajustar(tr, ab, ref, poof)
        for op, p in ops.items():
            reg(ab, op, p)
        if verbose:
            print(f"  {ab.nome}: {ops}  curva={[(c[0], round(c[1], 3)) for c in curva]}")
    return linhas


def main(modo):
    W = A.carregar()
    todas = []
    if modo == "loro":
        for cen in A.CENARIOS:
            for teste in ("URBANO", "FLORESTA"):
                tr = W[W.ROTA != teste].reset_index(drop=True)
                te = W[W.ROTA == teste].reset_index(drop=True)
                print(f"\n=== {cen}: teste {teste}")
                for r in rodar(tr, te, cen):
                    r["teste"] = teste
                    todas.append(r)
        saida = "v3_loro_celulas.csv"
    else:
        import avaliar_rotas_novas as N
        Wn = N.montar()
        for c in N.NOVAS:
            S._GT[c["id"]] = D.ler_gt(c)
            te = Wn[Wn.CELULA == c["id"]].reset_index(drop=True)
            tr = (W if c["treino"] is None else W[W.ROTA == c["treino"]]).reset_index(drop=True)
            for cen in A.CENARIOS:
                print(f"\n=== {c['id']} | {cen}")
                for r in rodar(tr, te, cen, verbose=False):
                    r["teste"] = c["id"]
                    todas.append(r)
        saida = "v3_novas_celulas.csv"
    L = pd.DataFrame(todas)
    L.to_csv(os.path.join(D.DADOS, saida), index=False)
    L["nome"] = L.politica + np.where(L.op.fillna("") != "", "[" + L.op.fillna("") + "]", "")
    pd.set_option("display.width", 220)
    if modo == "loro":
        t = L.groupby(["cenario", "nome"]).agg(media=("erro", "mean"), mediana=("erro", "median"),
                                               pior=("erro", "max"), custo=("custo", "mean"))
        print(t.round(3).sort_values(["cenario", "media"]).to_string())
    else:
        t = L.pivot_table(index=["cenario", "nome"], columns="teste", values=["erro", "custo"])
        print(t.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "loro")
