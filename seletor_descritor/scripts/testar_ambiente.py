"""O venv recriado reproduz a campanha? Roda o inicio de URBANO/mach_2.0 (30 pares) e compara par a par."""
import os, sys, shutil, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rodar_rotas_teste as RT
b0 = os.path.join(RT.RAIZ, "URBANO", "mach_2.0"); b = os.path.join(RT.DADOS, "_teste_ambiente"); img = os.path.join(b, "Resized"); os.makedirs(img, exist_ok=True)
g = pd.read_csv(os.path.join(b0, "Coord-Heading-Elev_1500_2.0.csv")).iloc[:31]; g.to_csv(os.path.join(b, "gt.csv"), index=False, float_format="%.8f")
for f in g.File.str.strip(): shutil.copy2(os.path.join(b0, "frames", "Resized", f), os.path.join(img, f))
RT.rotas = lambda: {"T": (b, "Resized", "gt.csv", "results", "URBANO", 2.0)}; ad = RT.C.carregar_adotados(); ok = True
for d in RT.DETECTORES:
    n = pd.read_csv(RT.rodar("T", d, ad)); v = pd.read_csv(os.path.join(b0, "results", RT.tag_de(d), f"resultados_{d}.csv")).iloc[:30]
    di = (n.INLIERS.values - v.INLIERS.values); dy = (n.YAW_EST.values - v.YAW_EST.values)
    print(f"AMBIENTE {d}: max|d inliers| {abs(di).max()}  max|d guinada| {abs(dy).max():.5f}", flush=True); ok &= abs(dy).max() < 0.02
print("AMBIENTE", "OK" if ok else "DIVERGE", flush=True); sys.exit(0 if ok else 1)
