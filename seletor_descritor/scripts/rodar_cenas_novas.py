# -*- coding: utf-8 -*-
"""Validacao externa: 3 cenas gravadas em 2026-12-19 (AGRICOLA_MT, URBANO_SP, CAATINGA_PE),
rota quadrada a Mach 0,5, reamostradas 1:N (N = 1, 2, 3, 4, 6, 8) -> 18 sequencias x 6 descritores.

Decisoes fixadas ANTES de ver qualquer resultado:
  - parametros OFAT v2 do URBANO nas tres cenas (cena nova nao tem OFAT; mesma regra do CHAMPAIGN);
  - configuracao identica a campanha (yaw_filter desligado, LightGlue completo, neurais em GPU);
  - avaliacao em avaliar_cenas_novas.py: treino nas 56 sequencias da dissertacao, teste nas 18 novas.
As imagens de trabalho ficam fora do OneDrive, em dados/_cenas_novas/.
Uso: python rodar_cenas_novas.py [--preparar]   (retoma: pula execucoes completas)"""
import os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import cv2, pandas as pd
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import rodar_rotas_teste as RT
from utils import recortar_frame_google_earth

ORIG = os.path.join(RT.RAIZ, "_candidatas_seletor"); DEST = os.path.join(RT.DADOS, "_cenas_novas")
CENAS = {"AGRICOLA_MT": 1810, "URBANO_SP": 2170, "CAATINGA_PE": 1810}; NS = [1, 2, 3, 4, 6, 8]

def preparar(cena):
    src = os.path.join(ORIG, cena, "mach_0.5"); df = pd.read_csv(os.path.join(src, f"Coord-Heading-Elev_{CENAS[cena]}_0.5.csv"))
    nomes = [str(x).strip() for x in df.File]; assert nomes == sorted(nomes) and len(nomes) == 492 and nomes[0] == "-000002.png"
    rec = os.path.join(DEST, cena, "recortes"); os.makedirs(rec, exist_ok=True)
    def um(f):
        alvo = os.path.join(rec, f)
        if not os.path.exists(alvo):
            im = cv2.imread(os.path.join(src, "frames", f)); assert im is not None and im.shape == (800, 640, 3), f
            cv2.imwrite(alvo + ".tmp.png", recortar_frame_google_earth(im)); os.replace(alvo + ".tmp.png", alvo)
    with ThreadPoolExecutor(8) as t: list(t.map(um, nomes))
    for n in NS:
        b = os.path.join(DEST, cena, f"sub{n}"); img = os.path.join(b, "Resized"); os.makedirs(img, exist_ok=True)
        sel = df.iloc[::n].reset_index(drop=True)
        for f in sel.File.str.strip():
            if not os.path.exists(os.path.join(img, f)): os.link(os.path.join(rec, f), os.path.join(img, f))
        gt = os.path.join(b, "gt.csv"); sel.to_csv(gt, index=False, float_format="%.8f")
        print(cena, n, RT.checar_alinhamento(img, gt), flush=True)

if __name__ == "__main__":
    for c in CENAS: preparar(c)
    if "--preparar" in sys.argv: sys.exit()
    R = {f"{c}_N{n}": (os.path.join(DEST, c, f"sub{n}"), "Resized", "gt.csv", "results", "URBANO", 0.5) for n in (8, 6, 4, 3, 2, 1) for c in CENAS}
    RT.rotas = lambda: R; ad = RT.C.carregar_adotados(); t0 = time.time(); erros = 0
    for i, (nome, det) in enumerate([(a, d) for a in R for d in RT.DETECTORES], 1):
        base = R[nome][0]; p = os.path.join(base, "results", RT.tag_de(det), f"resultados_{det}.csv"); nq = len(pd.read_csv(os.path.join(base, "gt.csv")))
        if os.path.isfile(p) and len(pd.read_csv(p)) == nq - 1: continue
        try:
            d = pd.read_csv(RT.rodar(nome, det, ad)); assert len(d) == nq - 1
            print(f"[{i}/108] {(time.time()-t0)/60:.1f} min {nome} {det} rel {100*d['ERRO_ACUM(m)'].iloc[-1]/d.DIST_REAL.sum():.3f}% inl {d.INLIERS.median():.0f} t {d['TEMPO(s)'].mean():.2f}", flush=True)
        except Exception: erros += 1; print("ERRO", nome, det, flush=True); traceback.print_exc()
    print("FIM erros", erros, flush=True)
