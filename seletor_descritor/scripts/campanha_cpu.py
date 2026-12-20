# -*- coding: utf-8 -*-
"""SuperPoint e LoFTR restritos a CPU nos sete Machs das tres rotas novas (42 execucoes), para completar as oito variantes
da campanha principal. Mesma configuracao de campanha_real.py, so muda o dispositivo. Retoma: pula o que existe.
Nao rodar nada pesado em paralelo: o tempo por quadro e medido aqui."""
import os, time, ctypes, traceback
import pandas as pd, campanha_real as P
RT, C, R = P.RT, P.C, P.RT.R; T0 = time.time()
if __name__ == "__main__":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); fila = [(c, m, d) for c in P.CENAS for m in reversed(P.MACHS) for d in ("SUPERPOINT", "LOFTR")]; erros = 0
    for i, (c, m, det) in enumerate(fila, 1):
        b = P.base(c, f"M{m}"); saida = f"results/{det}_CPU"; f = os.path.join(b, saida, f"resultados_{det}.csv"); n = len(pd.read_csv(os.path.join(b, "gt.csv"))) - 1
        if os.path.isfile(f) and len(pd.read_csv(f)) == n: continue
        p, nn = C.params_adotados(det, c, P.ofat(c)); RT.checar_alinhamento(os.path.join(b, "Resized"), os.path.join(b, "gt.csv"))
        cfg = {"detector": det, "device": "cpu", "mach": m, "paths": {"base_path": b, "images": "Resized", "ground_truth": "gt.csv", "output": saida, "map_tif": "."}, "camera": R.CAMERA,
               "detector_params": p, "matcher": {"nn_match_ratio": nn}, "display": {"show_plot": False, "show_images": False, "print_console": False},
               "map_matching": {"enabled": False}, "pipeline": {"yaw_filter": dict(C.FILTRO_OFF)}}
        try:
            RT.OdometriaVisual(RT.montar_config(cfg)).executar(); d = pd.read_csv(f)
            print(f"CPU [{i}/{len(fila)}] {(time.time()-T0)/60:.0f} min {c} M{m} {det} pares {len(d)}/{n} rel {100*d['ERRO_ACUM(m)'].iloc[-1]/d.DIST_REAL.sum():.3f}% {d['TEMPO(s)'].median():.2f} s/par", flush=True)
        except Exception: erros += 1; print("ERRO", c, m, det, flush=True); traceback.print_exc()
    print("CPU FIM erros", erros, flush=True)
