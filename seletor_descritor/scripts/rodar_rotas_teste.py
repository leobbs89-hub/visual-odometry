# -*- coding: utf-8 -*-
"""
Rotas de teste do seletor de descritor (18 execucoes, 6 descritores x 3 rotas).

  A) CHAMPAIGN_GRANDE/mach_1.0 (cena agricola de Illinois, fora da campanha).
     Decisao de projeto: cena nova SEM parametros OFAT proprios -> usa os
     parametros OFAT v2 da rota URBANO. Saida: results/_seletor/{TAG}/
     (prefixo "_" para nao casar com ^([A-Z]+)(?:_(GPU|CPU))?$, armadilha 5).

  B) VARSOB (sobreposicao variavel) para FLORESTA e URBANO, construida como
     Tese/estudo_sobreposicao.preparar() mas com passo variavel sobre os quadros
     do Mach 0.5 (cronograma CRONOGRAMA abaixo: 140 pares, 141 quadros, ultimo
     indice 447). Parametros OFAT v2 da propria rota.
     Saida: {ROTA}/_estudo_seletor/varsob/results/{TAG}/

Configuracao identica a Tese/campanha_ofat_v2.py: parametros via
ofat_v2_comum.params_adotados (inclui LightGlue modo completo no SuperPoint),
yaw_filter DESLIGADO (C.FILTRO_OFF), map matching desligado, neurais com
device auto (GPU). Sem variantes CPU.

O pipeline oficial (CODIGOS/visual-odometry) so e importado, nunca editado.

Uso:
    python rodar_rotas_teste.py               # prepara VARSOB, roda 18, resume
    python rodar_rotas_teste.py --preparar    # so prepara o VARSOB
    python rodar_rotas_teste.py --resumo      # so refaz o resumo dos CSVs
    python rodar_rotas_teste.py --rota VARSOB_FLORESTA --detector ORB
"""

import argparse
import os
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MESTRADO = r"C:\Users\bbs_l\OneDrive\Leandro\ITA\MESTRADO"
PIPE = os.path.join(MESTRADO, "CODIGOS", "visual-odometry")
TESE = os.path.join(MESTRADO, "Tese")
for p in (PIPE, TESE):
    if p not in sys.path:
        sys.path.insert(0, p)

import ofat_v2_comum as C                           # noqa: E402
import rodar_experimentos as R                      # noqa: E402
from main import montar_config                      # noqa: E402
from odometria_visual import OdometriaVisual         # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.abspath(os.path.join(AQUI, "..", "dados"))
RAIZ = os.path.join(TESE, "rotas_quadradas")

DETECTORES = ["ORB", "AKAZE", "SIFT", "SUPERPOINT", "LOFTR", "MATCHFORMER"]

# (passo N, numero de pares)
CRONOGRAMA = [(1, 30), (4, 10), (8, 6), (2, 15), (9, 4), (6, 8),
              (1, 30), (7, 6), (3, 15), (8, 6), (5, 10)]
MACH_BASE = 0.5


def tag_de(det):
    return det + ("_GPU" if det in R.NEURAL_DETECTORS else "")


def indices_varsob():
    idx = [0]
    passos = []
    for n, k in CRONOGRAMA:
        for _ in range(k):
            idx.append(idx[-1] + n)
            passos.append(n)
    return idx, passos


def checar_alinhamento(img_dir, csv_path):
    final = sorted(x for x in os.listdir(img_dir) if x.endswith(".png"))
    extras = [x for x in os.listdir(img_dir) if not x.endswith(".png")]
    esperado = [str(x).strip() for x in pd.read_csv(csv_path)["File"]]
    if final != esperado or extras:
        raise RuntimeError(f"Desalinhado: {img_dir} ({len(final)} png, extras={extras}) "
                           f"!= {csv_path} ({len(esperado)} linhas)")
    return len(final)


def preparar_varsob(rota):
    from pyproj import Geod
    idx, passos = indices_varsob()
    assert len(idx) == 141 and idx[-1] == 447, (len(idx), idx[-1])

    src = os.path.join(RAIZ, rota, f"mach_{MACH_BASE}")
    dst = os.path.join(RAIZ, rota, "_estudo_seletor", "varsob")
    img_dst = os.path.join(dst, "Resized")
    os.makedirs(img_dst, exist_ok=True)

    df = pd.read_csv(os.path.join(src, f"Coord-Heading-Elev_1500_{MACH_BASE}.csv"))
    if len(df) != 492:
        raise RuntimeError(f"{rota}: CSV do Mach 0.5 com {len(df)} linhas (esperado 492)")
    src_img = os.path.join(src, "frames", "Resized")
    # a fonte tambem precisa estar alinhada (armadilha 1)
    checar_alinhamento(src_img, os.path.join(src, f"Coord-Heading-Elev_1500_{MACH_BASE}.csv"))

    sel = df.iloc[idx].reset_index(drop=True)
    esperado = [str(x).strip() for x in sel["File"]]
    for f in set(os.listdir(img_dst)) - set(esperado):
        if f.endswith(".png"):
            os.remove(os.path.join(img_dst, f))
    for f in esperado:
        alvo = os.path.join(img_dst, f)
        if not os.path.exists(alvo):
            shutil.copy2(os.path.join(src_img, f), alvo)
    csv_dst = os.path.join(dst, "gt.csv")
    sel.to_csv(csv_dst, index=False, float_format="%.8f")
    nq = checar_alinhamento(img_dst, csv_dst)

    g = Geod(ellps="clrk66")
    _, _, d = g.inv(sel["Long"].values[:-1], sel["Lat"].values[:-1],
                    sel["Long"].values[1:], sel["Lat"].values[1:])
    cob = 2 * np.tan(np.deg2rad(30)) * sel["Altura"].to_numpy(float)[:-1]
    pd.DataFrame({"par": np.arange(1, len(d) + 1), "passo_N": passos,
                  "sobrep_esperada": 1 - d / cob}).to_csv(
        os.path.join(dst, "passos.csv"), index=False, float_format="%.6f")
    print(f"  VARSOB {rota}: {nq} quadros | sobrep {100*(1-d/cob).min():.1f}..."
          f"{100*(1-d/cob).max():.1f}% -> {dst}", flush=True)
    return dst


def rotas():
    """nome -> (base_path, images, ground_truth, output_parent, rota_params)."""
    cg = os.path.join(RAIZ, "CHAMPAIGN_GRANDE", "mach_1.0")
    out = {"CHAMPAIGN_GRANDE": (cg, "frames/Resized", "Coord-Heading-Elev_1500_1.0.csv",
                                "results/_seletor", "URBANO", 1.0)}
    for r in ("FLORESTA", "URBANO"):
        dst = os.path.join(RAIZ, r, "_estudo_seletor", "varsob")
        out[f"VARSOB_{r}"] = (dst, "Resized", "gt.csv", "results", r, MACH_BASE)
    return out


def rodar(nome, det, adot):
    base, imgs, gt, out_parent, rota_params, mach = rotas()[nome]
    checar_alinhamento(os.path.join(base, imgs), os.path.join(base, gt))
    det_params, nn = C.params_adotados(det, rota_params, adot)
    saida = f"{out_parent}/{tag_de(det)}"
    cfg = {
        "detector": det, "device": "auto", "mach": mach,
        "paths": {"base_path": base, "images": imgs, "ground_truth": gt,
                  "output": saida, "map_tif": "."},
        "camera": R.CAMERA,
        "detector_params": det_params,
        "matcher": {"nn_match_ratio": nn},
        "display": {"show_plot": False, "show_images": False, "print_console": False},
        "map_matching": {"enabled": False},
        "pipeline": {"yaw_filter": dict(C.FILTRO_OFF)},
    }
    OdometriaVisual(montar_config(cfg)).executar()
    return os.path.join(base, saida, f"resultados_{det}.csv")


def resumo():
    linhas, anom = [], []
    for nome, (base, imgs, gt, out_parent, _, _) in rotas().items():
        nq = len(pd.read_csv(os.path.join(base, gt)))
        for det in DETECTORES:
            p = os.path.join(base, out_parent, tag_de(det), f"resultados_{det}.csv")
            if not os.path.isfile(p):
                anom.append(f"{nome}/{tag_de(det)}: CSV ausente")
                continue
            d = pd.read_csv(p)
            if len(d) != nq - 1:
                anom.append(f"{nome}/{tag_de(det)}: {len(d)} linhas (esperado {nq-1})")
            erro = float(d["ERRO_ACUM(m)"].iloc[-1])
            dist = float(d["DIST_REAL"].sum())
            linhas.append(dict(rota=nome, descritor=tag_de(det), n_pares=len(d),
                               erro_final_m=erro, dist_total_m=dist,
                               erro_rel_pct=100 * erro / dist,
                               tempo_medio_s=float(d["TEMPO(s)"].mean()),
                               inliers_medianos=float(d["INLIERS"].median())))
    out = pd.DataFrame(linhas)
    os.makedirs(DADOS, exist_ok=True)
    saida = os.path.join(DADOS, "rotas_teste_resumo.csv")
    out.to_csv(saida, index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))
    print(f"[OK] {saida}")
    for a in anom:
        print(f"  ANOMALIA: {a}")
    return out, anom


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rota", nargs="+", default=list(rotas()))
    ap.add_argument("--detector", nargs="+", default=DETECTORES, choices=DETECTORES)
    ap.add_argument("--preparar", action="store_true")
    ap.add_argument("--resumo", action="store_true")
    args = ap.parse_args()

    if args.resumo:
        resumo()
        return 0
    print("Preparando VARSOB...", flush=True)
    for r in ("FLORESTA", "URBANO"):
        preparar_varsob(r)
    if args.preparar:
        return 0

    adot = C.carregar_adotados()
    combos = [(n, d) for n in args.rota for d in args.detector]
    t0, erros = time.time(), []
    print(f"\nRotas de teste | {len(combos)} execucoes | inicio {time.strftime('%H:%M:%S')}",
          flush=True)
    for i, (nome, det) in enumerate(combos, 1):
        ti = time.time()
        print(f"\n[{i}/{len(combos)}] {nome}/{tag_de(det)} | decorrido "
              f"{(ti-t0)/60:.1f} min", flush=True)
        try:
            p = rodar(nome, det, adot)
            d = pd.read_csv(p)
            e, dist = float(d["ERRO_ACUM(m)"].iloc[-1]), float(d["DIST_REAL"].sum())
            print(f"   OK {len(d)} pares | erro {e:.1f} m | rel {100*e/dist:.3f}% | "
                  f"inliers med {d['INLIERS'].median():.0f} | {time.time()-ti:.0f} s",
                  flush=True)
        except Exception as ex:                              # noqa: BLE001
            print(f"   ERRO: {ex}", flush=True)
            traceback.print_exc()
            erros.append(f"{nome}/{tag_de(det)}")
    print(f"\n{'='*60}\nFIM | {len(combos)-len(erros)} ok, {len(erros)} erros | "
          f"{(time.time()-t0)/60:.1f} min", flush=True)
    for e in erros:
        print(f"  x {e}")
    resumo()
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
