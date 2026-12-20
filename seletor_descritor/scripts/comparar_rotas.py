# -*- coding: utf-8 -*-
"""Compara FLORESTA e URBANO (campanha da tese + estudo de sobreposicao) com AGRICOLA_MT, CAATINGA_PE e URBANO_SP, por
descritor, com os parametros otimizados em cada rota. Limite de 3 graus: nas capturas a Mach >= 1,2 a proa gravada
difere ate ~2 graus da tabela nos quadros de entrada/saida de curva, em todos os descritores. Saidas: dados/comparacao_rotas.csv e tabelas no terminal."""
import os, glob
import numpy as np, pandas as pd
AQ = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(AQ, "..", "dados"); T = os.path.join(os.path.expanduser("~"), "OneDrive", "Leandro", "ITA", "MESTRADO", "Tese")
DS = ["ORB", "AKAZE", "SIFT", "SUPERPOINT_GPU", "LOFTR_GPU", "MATCHFORMER_GPU"]; MA = [.5, .8, 1., 1.2, 1.5, 1.8, 2.]; EX = [2.5, 3., 3.5, 4., 4.5, 5.]
VE = ["FLORESTA", "URBANO"]; NO = ["AGRICOLA_MT", "CAATINGA_PE", "URBANO_SP"]; ORD = VE + NO; L = []

def um(f, rota, m, d, nq):
    x = pd.read_csv(f); e = (x.YAW_EST - x.YAW_REAL).abs(); cv = x.YAW_REAL.abs() > .25 * m / .5; n = nq - 1
    L.append(dict(rota=rota, mach=m, desc=d.replace("_GPU", ""), rel=100 * x["ERRO_ACUM(m)"].iloc[-1] / (x.DIST_REAL.mean() * n), pulados=100 * (n - len(x)) / n,
                  inl=x.INLIERS.median(), inl_min=0 if len(x) < n else x.INLIERS.min(), reta=e[~cv].median(), curva=e[cv].median(), ruim=100 * ((e > 3).sum() + n - len(x)) / n, t=x["TEMPO(s)"].mean()))

for r in VE:
    for m in MA:
        b = os.path.join(T, "rotas_quadradas", r, f"mach_{m}"); nq = len(pd.read_csv(os.path.join(b, f"Coord-Heading-Elev_1500_{m}.csv")))
        for d in DS: um(glob.glob(os.path.join(b, "results", d, "resultados_*.csv"))[0], r, m, d, nq)
falta = []
for r in NO:
    for m in MA + EX:
        b = os.path.join(DD, "_cenas_novas", r, "real", f"M{m}" if m <= 2 else f"N{m / .5:g}")
        for d in DS:
            fs = glob.glob(os.path.join(b, "results", d, "resultados_*.csv"))
            if fs: um(fs[0], r, m, d, len(pd.read_csv(os.path.join(b, "gt.csv"))))
            else: falta.append(f"{r}/{m}/{d}")
s = pd.read_csv(os.path.join(T, "estudo_sobreposicao_resultados.csv"))
L += [dict(rota=a.ROTA, mach=a.MACH_EQ, desc=a.DETECTOR, rel=a.ERRO_REL_PCT, inl=a.INLIERS) for a in s.itertuples()]
L = pd.DataFrame(L); L.to_csv(os.path.join(DD, "comparacao_rotas.csv"), index=False, float_format="%.4f"); C = [d.replace("_GPU", "") for d in DS]
if falta: print("FALTAM", len(falta), falta[:6])
print("\nERRO RELATIVO %"); print(L.pivot_table(index=["rota", "mach"], columns="desc", values="rel").reindex(ORD, level=0)[C].round(2).to_string())
K = L[L.mach <= 2]
for n, v, f in (("mediana do erro %, 7 Machs", "rel", "median"), ("pior erro %", "rel", "max"), ("celulas > 2 %", "rel", lambda x: (x > 2).sum()), ("pares pulados %", "pulados", "mean"), ("pares com erro de guinada > 3 graus ou pulados, %", "ruim", "mean"),
                ("inliers medianos", "inl", "median"), ("menor contagem de inliers num par", "inl_min", "min"), ("erro de guinada mediano, retas", "reta", "median"), ("idem, curvas", "curva", "median"), ("s/quadro", "t", "mean")):
    print("\n" + n); print(K.pivot_table(index="rota", columns="desc", values=v, aggfunc=f).reindex(ORD)[C].round(3).to_string())
def borda(q): return q.pivot_table(index=["rota", "mach"], columns="desc", values="rel").dropna().rank(axis=1).mean()
B = {"FLO+URB": VE, **{"+" + r: VE + [r] for r in NO}, "+AGR+CAA": VE + NO[:2], "5 rotas": ORD}
print("\nposicao media (Borda, 1 = melhor)"); print(pd.DataFrame({k: borda(K[K.rota.isin(v)]) for k, v in B.items()}).T[C].round(2).to_string())
print("\nmediana / pior com cada conjunto"); print(pd.DataFrame({k: K[K.rota.isin(v)].groupby("desc").rel.agg(lambda x: f"{x.median():.2f} / {x.max():.1f}") for k, v in B.items()}).T[C].to_string())
print("\nmaior Mach equivalente com erro < 2 % em todos os Machs ate ele (acima de 2,0: extrapolacao)")
def lim(x):
    u = np.nan
    for m, e in sorted(zip(x.mach, x.rel)):
        if m < 1: continue            # 0,5 e 0,8 falham por acumulo de passos, nao por sobreposicao
        if not e < 2: break
        u = m
    return u
print(L.groupby(["rota", "desc"]).apply(lim).unstack().reindex(ORD)[C].to_string())

# ---- guinada (circulos): erro de rotacao mediano e % de pares com erro < 5 graus; par pulado conta como erro
G = []
for r in ORD:
    for g in (8, 12, 16, 20, 25, 30):
        b = os.path.join(T, "rotas_quadradas", r, "_estudo_guinada", f"circ{g:02d}") if r in VE else os.path.join(DD, "_cenas_novas", r, "real", f"C{g:02d}")
        for d in DS:
            fs = glob.glob(os.path.join(b, "results", d, "resultados_*.csv"))
            if not fs: continue
            x = pd.read_csv(fs[0]); n = len(pd.read_csv(os.path.join(b, "gt.csv"))) - 1; e = ((x.YAW_EST - x.YAW_REAL + 180) % 360 - 180).abs(); G.append((r, g, d.replace("_GPU", ""), e.median(), 100 * (e < 5).sum() / n, x.INLIERS.median()))
G = pd.DataFrame(G, columns="rota guinada desc erro acerto inl".split())
for v, n in (("erro", "GUINADA: erro de rotacao mediano (graus)"), ("acerto", "GUINADA: % de pares com erro < 5 graus")): print("\n" + n); print(G.pivot_table(index=["rota", "guinada"], columns="desc", values=v).reindex(ORD, level=0)[[c for c in C if c in set(G.desc)]].round(2).to_string())
# ---- altitude (retas): erro relativo por GSD
H = []
for r in ORD:
    alts = (1000, 1500, 2250, 3000) if r in VE else [(2170 if r == "URBANO_SP" else 1810) + k for k in (-500, 0, 750, 1500)]
    for h, rot in zip(alts, ("1,7", "2,6", "3,9", "5,2")):
        for k in (1, 2, 3, 4):
            b = os.path.join(T, "rotas_quadradas", r, "_estudo_altitude_reta", f"alt{h}", f"sub{k}") if r in VE else os.path.join(DD, "_cenas_novas", r, "real", f"H{h}N{k}")
            for d in DS:
                fs = glob.glob(os.path.join(b, "results", d, "resultados_*.csv"))
                if fs: x = pd.read_csv(fs[0]); n = len(pd.read_csv(os.path.join(b, "gt.csv"))) - 1; H.append((r, rot, k, d.replace("_GPU", ""), 100 * x["ERRO_ACUM(m)"].iloc[-1] / (x.DIST_REAL.mean() * n)))
H = pd.DataFrame(H, columns="rota gsd N desc rel".split()); H.to_csv(os.path.join(DD, "comparacao_altitude.csv"), index=False)
for sel, n in ((H.N <= 2, "N = 1 e 2 (sobreposicao 79 e 59 %)"), (H.N == 4, "N = 4 (18 %)")):
    print("\nALTITUDE: mediana do erro relativo %, " + n + ", por GSD m/px"); print(H[sel].pivot_table(index=["rota", "gsd"], columns="desc", values="rel", aggfunc="median").reindex(ORD, level=0)[C].round(2).to_string())
