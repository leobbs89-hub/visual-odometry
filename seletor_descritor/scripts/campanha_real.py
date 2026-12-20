# -*- coding: utf-8 -*-
"""AGRICOLA_MT, CAATINGA_PE e URBANO_SP com o protocolo completo da tese, sobre gravacoes reais (2026-12-19/20):
  OFAT   : 1o par real a Mach 1,0 (metodo de Tese/ofat_v2.py, sem mudancas);
  M0.5.. : 7 Machs da rota quadrada, cada um gravado;        N5..N10 : Mach 0,5 reamostrado (estudo_sobreposicao.py);
  C08..  : 6 circulos (estudo_guinada.py);                   H{alt}N{1..4}: retas em 4 altitudes (estudo_altitude.py).
yaw_filter desligado, LightGlue completo, neurais em GPU. Saida: dados/_cenas_novas/{CENA}/real/{SEQ}/results/{TAG}/.
Retoma: pula o que existe. Execucoes ja feitas com as MESMAS imagens e os MESMOS parametros sao copiadas.
Uso: python campanha_real.py --preparar | --ofat | (nada: tudo)     [--cena C ...]"""
import os, sys, json, time, shutil, traceback, ctypes
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd, rodar_cenas_novas as N, campanha_cenas_novas as A
RT, C, O = N.RT, N.RT.C, A.O; ALT = N.CENAS; CENAS = ["AGRICOLA_MT", "CAATINGA_PE", "URBANO_SP"]
if "--cena" in sys.argv: CENAS = [c for c in CENAS if c in sys.argv]
MACHS = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]; CIRC = [8, 12, 16, 20, 25, 30]; DH = (-500, 0, 750, 1500); T0 = time.time()

def seqs(c):
    h = [ALT[c] + d for d in DH]
    return [f"M{m}" for m in MACHS] + [f"N{n}" for n in range(5, 11)] + [f"C{g:02d}" for g in CIRC] + [f"H{x}N{n}" for x in h for n in (1, 2, 3, 4)]
def base(c, s): return os.path.join(N.DEST, c, "real", s)

def fonte(c, s):
    """(pasta dos brutos 640x800, DataFrame do ground truth) da sequencia."""
    o = os.path.join(N.ORIG, c); a = ALT[c]; q = lambda m: os.path.join(o, f"mach_{m}")
    if s[0] in "MN":
        m, k = (s[1:], 1) if s[0] == "M" else ("0.5", int(s[1:])); return os.path.join(q(m), "frames"), pd.read_csv(os.path.join(q(m), f"Coord-Heading-Elev_{a}_{m}.csv")).iloc[::k]
    if s[0] == "C": p = os.path.join(o, "_estudo_guinada", f"circ{s[1:]}"); return os.path.join(p, "frames"), pd.read_csv(os.path.join(p, "gt.csv"))
    x, n = s[1:].split("N"); p = os.path.join(o, "_estudo_altitude_reta", f"alt{x}"); return os.path.join(p, "frames"), pd.read_csv(os.path.join(p, "gt.csv")).iloc[::int(n)]

def preparar(c, s):
    fr, df = fonte(c, s); b = base(c, s); img = os.path.join(b, "Resized"); os.makedirs(img, exist_ok=True); nomes = list(df.File.str.strip())
    assert nomes == sorted(nomes) and nomes[0] == "-000002.png"
    def um(f):
        p = os.path.join(img, f)
        if not os.path.exists(p):
            im = cv2.imread(os.path.join(fr, f)); assert im is not None and im.shape == (800, 640, 3), (c, s, f)
            cv2.imwrite(p + ".tmp.png", N.recortar_frame_google_earth(im)); os.replace(p + ".tmp.png", p)
    with ThreadPoolExecutor(8) as t: list(t.map(um, nomes))
    df.to_csv(os.path.join(b, "gt.csv"), index=False, float_format="%.8f"); return RT.checar_alinhamento(img, os.path.join(b, "gt.csv"))

def ofat(c):
    d = os.path.join(N.DEST, c, "ofat_real"); js = os.path.join(d, "params_adotados.json")
    if os.path.exists(js): return json.load(open(js, encoding="utf-8"))
    g = pd.read_csv(os.path.join(base(c, "M1.0"), "gt.csv")).iloc[:2]; nomes = list(g.File.str.strip()); im = lambda f: cv2.imread(f)
    velho = os.path.join(N.DEST, c, "ofat_par1"); vf = sorted(os.listdir(os.path.join(velho, c, "Resized")))
    if all(np.array_equal(im(os.path.join(base(c, "M1.0"), "Resized", a)), im(os.path.join(velho, c, "Resized", b))) for a, b in zip(nomes, vf)):
        shutil.copytree(velho, d, dirs_exist_ok=True); print(c, "OFAT: par real identico ao reamostrado, reaproveitada", flush=True)
    else:
        def prep(r):
            dst = os.path.join(d, c); rz = os.path.join(dst, "Resized"); os.makedirs(rz, exist_ok=True)
            for f in nomes: shutil.copy2(os.path.join(base(c, "M1.0"), "Resized", f), os.path.join(rz, f))
            g.to_csv(os.path.join(dst, "gt.csv"), index=False, float_format="%.8f"); return dst, nomes
        C.OTIM_DIR = d; O.preparar_par = prep; O.ler_metricas = A.metricas; O.ROTAS = [c]; df = O.rodar([c], O.DESCRITORES)
        df.to_csv(os.path.join(d, "resumo_inliers.csv"), index=False); ad = O.escolher(df); O.relatorio(df, ad); json.dump(ad, open(js, "w", encoding="utf-8"), indent=2, default=float)
    ad = json.load(open(js, encoding="utf-8")); v = json.load(open(os.path.join(velho, "params_adotados.json"), encoding="utf-8"))
    for k in ad: print("ADOTADO", c, k, ad[k][c]["vencedores"], "" if ad[k][c]["vencedores"] == v[k][c]["vencedores"] else "(reamostrada: %s)" % v[k][c]["vencedores"], flush=True)
    return ad

def reaproveitar(c, s, det, ad):
    n = 1 if s == "M0.5" else int(s[1:]) if s[0] == "N" else None
    if n is None: return None
    v = json.load(open(os.path.join(N.DEST, c, "ofat_par1", "params_adotados.json"), encoding="utf-8")); k = lambda r: json.dumps([r["detector_params"], r["nn_match_ratio"]], sort_keys=True)
    ops = [("results", A.OFICIAL[det]["URBANO"])] + [("results_ofat_par1", v[det][c])]
    for pasta, p in ops:
        o = os.path.join(N.DEST, c, f"sub{n}", pasta, RT.tag_de(det))
        mesmos = k(p) == k(ad[det][c]) or (det in ("SUPERPOINT", "LOFTR", "MATCHFORMER") and p["vencedores"] == ad[det][c]["vencedores"])
        if mesmos and os.path.isfile(os.path.join(o, f"resultados_{det}.csv")): return o

if __name__ == "__main__":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # nao deixa o Windows suspender durante a execucao
    for c in CENAS:
        for s in seqs(c): preparar(c, s)
        print(c, "preparada", len(seqs(c)), "sequencias", flush=True)
    if "--preparar" in sys.argv: sys.exit()
    AD = {c: ofat(c) for c in CENAS}
    if "--ofat" in sys.argv: sys.exit()
    ordem = [(c, s, d) for bloco in "MNCH" for c in CENAS for s in seqs(c) if s[0] == bloco for d in RT.DETECTORES]; erros = 0
    for i, (c, s, det) in enumerate(ordem, 1):
        b = base(c, s); saida = os.path.join(b, "results", RT.tag_de(det)); f = os.path.join(saida, f"resultados_{det}.csv")
        if os.path.isfile(f): continue
        o = reaproveitar(c, s, det, AD[c])
        if o: shutil.copytree(o, saida, dirs_exist_ok=True); continue
        RT.rotas = lambda: {"x": (b, "Resized", "gt.csv", "results", c, 0.5)}
        try:
            d = pd.read_csv(RT.rodar("x", det, AD[c])); n = len(pd.read_csv(os.path.join(b, "gt.csv"))) - 1
            print(f"[{i}/{len(ordem)}] {(time.time()-T0)/60:.0f} min {c} {s} {det} pares {len(d)}/{n} rel {100*d['ERRO_ACUM(m)'].iloc[-1]/d.DIST_REAL.sum():.3f}%", flush=True)
        except Exception: erros += 1; print("ERRO", c, s, det, flush=True); traceback.print_exc()
    print("CAMPANHA REAL FIM erros", erros, flush=True)
