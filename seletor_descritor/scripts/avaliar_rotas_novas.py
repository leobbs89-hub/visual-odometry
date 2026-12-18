"""
Teste nas rotas NOVAS (nenhuma usada para escolher modelo/hiperparametro):
  CHAMPAIGN_GRANDE  (cena agricola, EUA, curvas fechadas)  <- treino: FLORESTA+URBANO (tudo)
  VARSOB_URBANO     (sobreposicao variavel 90 -> 1 %)       <- treino: so FLORESTA
  VARSOB_FLORESTA   (sobreposicao variavel 90 -> 7 %)       <- treino: so URBANO
(VARSOB reusa as imagens do Mach 0.5 da propria rota, por isso o treino e na outra cena.)
Saida: dados/rotas_novas_celulas.csv, dados/rotas_novas_escolhas.csv, dados/W_rotas_novas.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import avaliar_v2 as A  # noqa: E402
import caracteristicas as C  # noqa: E402
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
import seletor as S  # noqa: E402

warnings.filterwarnings("ignore")
R = D.ROTAS_DIR
NOVAS = [
    dict(id="NOVA/CHAMPAIGN_GRANDE/M1.0", base=os.path.join(R, "CHAMPAIGN_GRANDE", "mach_1.0"),
         gt=os.path.join(R, "CHAMPAIGN_GRANDE", "mach_1.0", "Coord-Heading-Elev_1500_1.0.csv"),
         res=os.path.join(R, "CHAMPAIGN_GRANDE", "mach_1.0", "results", "_seletor"), treino=None),
    dict(id="NOVA/VARSOB_URBANO/var", base=os.path.join(R, "URBANO", "_estudo_seletor", "varsob"),
         gt=os.path.join(R, "URBANO", "_estudo_seletor", "varsob", "gt.csv"),
         res=os.path.join(R, "URBANO", "_estudo_seletor", "varsob", "results"), treino="FLORESTA"),
    dict(id="NOVA/VARSOB_FLORESTA/var", base=os.path.join(R, "FLORESTA", "_estudo_seletor", "varsob"),
         gt=os.path.join(R, "FLORESTA", "_estudo_seletor", "varsob", "gt.csv"),
         res=os.path.join(R, "FLORESTA", "_estudo_seletor", "varsob", "results"), treino="URBANO"),
    dict(id="NOVA/VARSOB_CHAMPAIGN/var", base=os.path.join(R, "CHAMPAIGN_GRANDE", "_estudo_seletor", "varsob"),
         gt=os.path.join(R, "CHAMPAIGN_GRANDE", "_estudo_seletor", "varsob", "gt.csv"),
         res=os.path.join(R, "CHAMPAIGN_GRANDE", "_estudo_seletor", "varsob", "results"), treino=None),
]
# Rotas CHAMPAIGN pequenas (geometria antiga: 77-85 graus/quadro, curva em 1-2 quadros):
# so como teste de estresse, fora da conclusao principal.
ESTRESSE = [
    dict(id=f"ESTRESSE/{n}/M1.0", base=os.path.join(R, n, "mach_1.0"),
         gt=os.path.join(R, n, "mach_1.0", f"Coord-Heading-Elev_{h}_1.0.csv"),
         res=os.path.join(R, n, "mach_1.0", "results", "_seletor"), treino=None)
    for n, h in (("CHAMPAIGN", 1500), ("CHAMPAIGN_ALT3500", 3500), ("CHAMPAIGN_ALT7000", 7000))
]
NOVAS = NOVAS + ESTRESSE


def pares_celula(c):
    """Como dados.carregar_celula, mas preenche par pulado pelo pipeline como
    'nao estimado' (posicao e proa mantidas = YAW_EST 0, DIST_EST 0, 0 inliers)."""
    dfs = []
    for tag in D.POOL:
        d = pd.read_csv(D._csv_resultado(os.path.join(c["res"], tag)))
        d["DESC"] = tag
        dfs.append(d)
    n = max(d.IMG.max() for d in dfs) + 1
    ref = max(dfs, key=len).set_index("IMG")
    out = []
    for d in dfs:
        d = d.set_index("IMG").reindex(range(n))
        falt = d.YAW_EST.isna()
        if falt.any():
            print(f"  {c['id']}/{d.DESC.dropna().iloc[0]}: pares pulados {list(d.index[falt])}")
            d.loc[falt, ["YAW_EST", "DIST_EST", "INLIERS", "MATCHES"]] = 0.0
            d.loc[falt, "YAW_FILTRADO"] = False
            d.loc[falt, "TEMPO(s)"] = d["TEMPO(s)"].median()
            d.loc[falt, ["YAW_REAL", "DIST_REAL"]] = ref.loc[falt[falt].index, ["YAW_REAL", "DIST_REAL"]].values
            d.loc[falt, "DESC"] = d.DESC.dropna().iloc[0]
        out.append(d.reset_index())
    df = pd.concat(out, ignore_index=True)
    df["CELULA"] = c["id"]
    return df


def montar():
    cache = os.path.join(D.DADOS, "W_rotas_novas.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    Ws = []
    for c in NOVAS:
        P = pares_celula(c)
        F = C.caract_celula(c["base"], c["gt"])
        F["CELULA"] = c["id"]
        Ws.append(S.tabela_larga(P, F))
    W = pd.concat(Ws, ignore_index=True)
    W.to_csv(cache, index=False)
    return W


def main():
    Wn = montar()
    Wt = A.carregar()
    for c in NOVAS:
        S._GT[c["id"]] = D.ler_gt(c)
    linhas = []
    for c in NOVAS:
        te = Wn[Wn.CELULA == c["id"]].reset_index(drop=True)
        tr = (Wt if c["treino"] is None else Wt[Wt.ROTA == c["treino"]]).reset_index(drop=True)
        for nome_cen, cen in A.CENARIOS.items():
            print(f"\n=== {c['id']} | {nome_cen} | treino: {c['treino'] or 'FLORESTA+URBANO'} ({len(tr)} pares)")
            ls, sbs = A.rodar_cenario(tr, te, cen, verbose=False)
            for r in ls:
                r.update(cenario=nome_cen, teste=c["id"])
            linhas += ls
            g = pd.DataFrame(ls)
            g["nome"] = g.politica + np.where(g.op.fillna("") != "", "[" + g.op.fillna("") + "]", "")
            print(g[["nome", "erro", "custo"]].sort_values("erro").round(3).to_string(index=False))
    L = pd.DataFrame(linhas)
    L.to_csv(os.path.join(D.DADOS, "rotas_novas_celulas.csv"), index=False)


if __name__ == "__main__":
    main()
