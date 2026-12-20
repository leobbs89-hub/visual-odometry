# -*- coding: utf-8 -*-
"""Confere as gravacoes reais das cenas novas antes da campanha: contagem, tamanho, quadros repetidos, nitidez e se o
quadro gravado a Mach 1,0/1,5/2,0 e o mesmo ponto do Mach 0,5 (quadro k*(i+2)-2) -> mede tambem a diferenca de imagem."""
import os, sys, hashlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd, campanha_real as Z
def uma(a):
    c, s = a; cv2.setNumThreads(1); fr, df = Z.fonte(c, s); n = list(df.File.str.strip()); br = sorted(f for f in os.listdir(fr) if f.endswith(".png")); L = []; h = []
    esper = len(pd.read_csv(os.path.join(os.path.dirname(fr), "gt.csv"))) + 2 if s[0] in "CH" else len(df) + 2
    ref = Z.fonte(c, "M0.5") if s in ("M1.0", "M1.5", "M2.0") else None; k = int(float(s[1:]) / .5) if ref else 0; D = []
    for i, f in enumerate(n):
        im = cv2.imread(os.path.join(fr, f)); 
        if im is None or im.shape != (800, 640, 3): return dict(cena=c, seq=s, erro=f)
        g = cv2.cvtColor(im[80:720], cv2.COLOR_BGR2GRAY); h.append(hashlib.md5(g.tobytes()).hexdigest()); L.append((cv2.Laplacian(g, cv2.CV_64F).var(), (g < 3).mean()))
        q = k * (i + 2) - 2                     # o dataset comeca em t = 2 s: o ponto k*(i+2)*passo do Mach 0,5
        if ref and q < len(ref[1]):
            r = cv2.cvtColor(cv2.imread(os.path.join(ref[0], ref[1].File.iloc[q].strip()))[80:720], cv2.COLOR_BGR2GRAY); (dx, dy), _ = cv2.phaseCorrelate(np.float32(r), np.float32(g), cv2.createHanningWindow((640, 640), cv2.CV_32F))
            D.append((np.abs(r.astype(int) - g).mean(), np.hypot(dx, dy), cv2.Laplacian(r, cv2.CV_64F).var() / L[-1][0]))
    L = np.array(L); o = dict(cena=c, seq=s, brutos=len(br), esperado=esper, repetidos=len(h) - len(set(h)), nit_min=L[:, 0].min(), nit_med=np.median(L[:, 0]), preto=100 * L[:, 1].max())
    if D: D = np.array(D); o.update(dif_med=np.median(D[:, 0]), dif_max=D[:, 0].max(), desl_med=np.median(D[:, 1]), desl_max=D[:, 1].max(), nit05_sobre_real_max=D[:, 2].max())
    return o
if __name__ == "__main__":
    J = [(c, s) for c in Z.CENAS for s in Z.seqs(c) if s[0] in "MC" or s.endswith("N1")]; J = [(c, s) for c, s in J if os.path.isdir(Z.fonte(c, s)[0]) and len(os.listdir(Z.fonte(c, s)[0])) > 5]
    with ProcessPoolExecutor(6) as ex: R = pd.DataFrame(ex.map(uma, J))
    print(R.round(2).to_string()); print("problemas:", R[(R.brutos != R.esperado) | (R.repetidos > 0)][["cena", "seq"]].values.tolist())
