# -*- coding: utf-8 -*-
"""AGRICOLA_MT, URBANO_SP e CAATINGA_PE nas condicoes da campanha da tese, para decidir se entram nela (2026-12-19).
1) OFAT v2 por rota (ofat_v2.py sem mudar o metodo: 1o par a Mach 1,0, 10 000 pontos, regra de 1 %), gravada fora
   de Tese/, sem tocar no params_adotados.json oficial;
2) 7 Machs da campanha + extrapolacao (N = 5 a 10, como em Tese/estudo_sobreposicao.py), com os parametros da rota.
   So o Mach 0,5 foi gravado: N inteiro equivale ao Mach N x 0,5; 0,8 1,2 e 1,8 pegam o quadro mais proximo.
3) so AGRICOLA_MT, sensibilidade: OFAT dos classicos no par com menos inliers do SIFT. Escolhe olhando o par que
   falha; serve para saber se a falha tem conserto, nao como resultado.
Saidas em dados/_cenas_novas/{CENA}/: ofat_{par1,liso}/ e sub{N}/results_ofat_{par1,liso}/{TAG}/. Quando a OFAT escolhe
os mesmos parametros do URBANO, o resultado fica em sub{N}/results/ (rodar_cenas_novas.py). Retoma execucoes prontas."""
import os, sys, json, time, shutil, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, rodar_cenas_novas as N
RT = N.RT; C = RT.C
import ofat_v2 as O
CENAS = ["AGRICOLA_MT", "CAATINGA_PE", "URBANO_SP"]; CLAS = ["ORB", "AKAZE", "SIFT"]; NS = [1, 1.6, 2, 2.4, 3, 3.6, 4, 5, 6, 7, 8, 9, 10]
OFICIAL = json.load(open(C.PARAMS_JSON, encoding="utf-8")); T0 = time.time()

def sub(c, n):
    b = os.path.join(N.DEST, c, f"sub{n}"); gt = os.path.join(b, "gt.csv"); img = os.path.join(b, "Resized")
    if not os.path.exists(gt):
        df = pd.read_csv(os.path.join(N.DEST, c, "sub1", "gt.csv")); os.makedirs(img, exist_ok=True)
        i = np.floor(np.arange(0, len(df), n) + 0.5).astype(int); sel = df.iloc[i[i < len(df)]].reset_index(drop=True)
        for f in sel.File.str.strip():
            if not os.path.exists(os.path.join(img, f)): os.link(os.path.join(N.DEST, c, "recortes", f), os.path.join(img, f))
        sel.to_csv(gt, index=False, float_format="%.8f")
    RT.checar_alinhamento(img, gt); return b

def preparar(c, tipo):
    k = 0
    if tipo == "liso": x = pd.read_csv(os.path.join(N.DEST, c, "sub2", "results", "SIFT", "resultados_SIFT.csv")); k = int(x.IMG[x.INLIERS.idxmin()])
    df = pd.read_csv(os.path.join(N.DEST, c, "sub2", "gt.csv")).iloc[k:k + 2]
    dst = os.path.join(N.DEST, c, f"ofat_{tipo}", c); rz = os.path.join(dst, "Resized"); os.makedirs(rz, exist_ok=True); nomes = list(df.File.str.strip())
    for f in nomes: shutil.copy2(os.path.join(N.DEST, c, "recortes", f), os.path.join(rz, f))
    df.to_csv(os.path.join(dst, "gt.csv"), index=False, float_format="%.8f"); assert sorted(os.listdir(rz)) == nomes
    return dst, nomes

def metricas(out, det):   # par sem correspondencias suficientes -> zero inliers, nao erro
    try: d = pd.read_csv(os.path.join(out, f"resultados_{det}.csv"))
    except Exception: d = []
    return {a: float(d[b].iloc[0]) if len(d) else 0. for a, b in (("inliers", "INLIERS"), ("matches", "MATCHES"), ("kpt1", "KPT1"), ("kpt2", "KPT2"))}

def ofat(c, tipo, dets):
    C.OTIM_DIR = os.path.join(N.DEST, c, f"ofat_{tipo}"); O.preparar_par = lambda r: preparar(r, tipo); O.ler_metricas = metricas; O.ROTAS = [c]
    js = os.path.join(C.OTIM_DIR, "params_adotados.json")
    if not os.path.exists(js):
        df = O.rodar([c], dets); df.to_csv(os.path.join(C.OTIM_DIR, "resumo_inliers.csv"), index=False); ad = O.escolher(df); O.relatorio(df, ad)
        json.dump(ad, open(js, "w", encoding="utf-8"), indent=2, default=float)
    ad = json.load(open(js, encoding="utf-8"))
    for d in dets: print("ADOTADO", c, tipo, d, ad[d][c]["vencedores"], "= URBANO" if igual(ad, d, c) else "", flush=True)
    return ad

def igual(ad, det, c):
    a, u = ad[det][c], OFICIAL[det]["URBANO"]; f = lambda r: {k: v for k, v in r["detector_params"].items()}
    return a["nn_match_ratio"] == u["nn_match_ratio"] and a["vencedores"] == u["vencedores"] if det in CLAS else a["vencedores"] == u["vencedores"]

def rota(c, tipo, ad, ns):
    for n in ns:
        b = sub(c, n); nq = len(pd.read_csv(os.path.join(b, "gt.csv"))); nome = f"{c}_N{n}"
        for det in ad:
            saida = "results" if igual(ad, det, c) else f"results_ofat_{tipo}"
            RT.rotas = lambda: {nome: (b, "Resized", "gt.csv", saida, c, 0.5)}
            if os.path.isfile(os.path.join(b, saida, RT.tag_de(det), f"resultados_{det}.csv")): continue
            try:
                d = pd.read_csv(RT.rodar(nome, det, ad))
                print(f"ROTA {(time.time()-T0)/60:.0f} min {nome} {tipo} {det} pares {len(d)}/{nq-1} rel {100*d['ERRO_ACUM(m)'].iloc[-1]/d.DIST_REAL.sum():.3f}%", flush=True)
            except Exception: print("ERRO", nome, tipo, det, flush=True); traceback.print_exc()

if __name__ == "__main__":
    if "--preparar" in sys.argv:
        for c in CENAS: print(c, preparar(c, "par1")[1], [len(pd.read_csv(os.path.join(sub(c, n), "gt.csv"))) for n in NS], flush=True)
        sys.exit()
    ad = {c: ofat(c, "par1", O.DESCRITORES) for c in CENAS}
    for c in CENAS: rota(c, "par1", ad[c], NS)
    rota("AGRICOLA_MT", "liso", ofat("AGRICOLA_MT", "liso", CLAS), [1, 2, 3, 4])
    print("CAMPANHA FIM", flush=True)
