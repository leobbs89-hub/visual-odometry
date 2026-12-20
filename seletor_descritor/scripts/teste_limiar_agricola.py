# -*- coding: utf-8 -*-
"""A falha de ORB/AKAZE na AGRICOLA vem do limiar do detector? Repete a execucao da campanha mudando
SO o limiar: ORB fastThreshold (padrao 20, fora da varredura) e AKAZE threshold (1e-4 e o menor varrido).
Uso: teste_limiar_agricola.py ORB 5 1.0  -> results_limiar/ORB_5/"""
import os, sys, copy, pandas as pd, campanha_real as P
RT, C, R = P.RT, P.C, P.RT.R
det, val, m = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); c = sys.argv[4] if len(sys.argv) > 4 else "AGRICOLA_MT"
b = P.base(c, f"M{m}"); p, nn = C.params_adotados(det, c, P.ofat(c)); p = copy.deepcopy(p)
p[det.lower()]["fastThreshold" if det == "ORB" else "threshold"] = int(val) if det == "ORB" else val
saida = f"results_limiar/{det}_{sys.argv[2]}"
cfg = {"detector": det, "device": "cpu", "mach": m, "paths": {"base_path": b, "images": "Resized", "ground_truth": "gt.csv", "output": saida, "map_tif": "."}, "camera": R.CAMERA,
       "detector_params": p, "matcher": {"nn_match_ratio": nn}, "display": {"show_plot": False, "show_images": False, "print_console": False},
       "map_matching": {"enabled": False}, "pipeline": {"yaw_filter": dict(C.FILTRO_OFF)}}
RT.OdometriaVisual(RT.montar_config(cfg)).executar()
d = pd.read_csv(os.path.join(b, saida, f"resultados_{det}.csv")); n = len(pd.read_csv(os.path.join(b, "gt.csv"))) - 1
ey = ((d.YAW_EST - d.YAW_REAL + 180) % 360 - 180).abs()
print(f"LIMIAR {c} M{m} {det} {sys.argv[2]}: pulados {n-len(d)}/{n} >3graus {(ey>3).sum()} inliers min {d.INLIERS.min()} med {d.INLIERS.median():.0f} kpt med {d.KPT1.median():.0f} erro {d['ERRO_ACUM(m)'].iloc[-1]:.0f} m = {100*d['ERRO_ACUM(m)'].iloc[-1]/82122:.2f}% t {d['TEMPO(s)'].median():.2f}")
