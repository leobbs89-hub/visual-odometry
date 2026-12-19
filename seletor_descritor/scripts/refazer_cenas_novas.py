# -*- coding: utf-8 -*-
"""Refaz execucoes das cenas novas que pararam por erro do pipeline e as 3 cujo tempo foi contaminado.
Erro: detectors.py desempacota "m, n" do knnMatch(k=2) e para quando o segundo quadro tem um unico ponto
(lavoura lisa, ORB/AKAZE). Aqui essas respostas sao descartadas: o par fica sem correspondencias e e pulado,
como ja acontece com menos de 8. Corrigido tambem em visual-odometry/detectors.py (_filtrar_razao) em 2026-12-19."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, rodar_cenas_novas as N, detectors as DT
RT = N.RT

class _Mat:
    def __init__(self, m): self.m = m
    def knnMatch(self, a, b, k): return [x for x in self.m.knnMatch(a, b, k=k) if len(x) == k]

for K in (DT.OrbDetector, DT.AkazeDetector, DT.SiftDetector):
    def novo(self, *a, _o=K.__init__, **kw): _o(self, *a, **kw); self.mat = _Mat(self.mat)
    K.__init__ = novo

R = {f"{c}_N{n}": (os.path.join(N.DEST, c, f"sub{n}"), "Resized", "gt.csv", "results", "URBANO", 0.5) for n in (8, 6, 4, 3, 2, 1) for c in N.CENAS}
RT.rotas = lambda: R; ad = RT.C.carregar_adotados()
REFAZ = {("AGRICOLA_MT_N8", "MATCHFORMER"), ("URBANO_SP_N8", "ORB"), ("URBANO_SP_N8", "AKAZE")}; faltou = 0
for nome in R:
    for det in RT.DETECTORES:
        p = os.path.join(R[nome][0], "results", RT.tag_de(det), f"resultados_{det}.csv")
        if os.path.isfile(p) and (nome, det) not in REFAZ: continue
        d = pd.read_csv(RT.rodar(nome, det, ad)); nq = len(pd.read_csv(os.path.join(R[nome][0], "gt.csv")))
        print(f"REFEITO {nome} {det} pares {len(d)}/{nq-1} t {d['TEMPO(s)'].mean():.3f}", flush=True)
