"""
Carregamento dos resultados por par ja gravados pelo pipeline e "replay" da
integracao da trajetoria.

O pipeline (odometria_visual.py) e markoviano por par: para o par (i, i+1)
  proa  <- (proa - yaw_delta) % 360          (YAW_EST = -yaw_delta)
  pos   <- geod.fwd(pos, proa, dist)          (dist do GPS no par 0: GPS_SEED)
com proa inicial = proa real do quadro 0. Logo, qualquer politica que escolha,
para cada par, o (YAW_EST, DIST_EST) de um descritor diferente pode ser avaliada
offline, sem rodar o pipeline de novo. `replay` reproduz o ERRO_ACUM gravado
(checado em validar_replay.py).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
from pyproj import Geod

MESTRADO = r"C:\Users\bbs_l\OneDrive\Leandro\ITA\MESTRADO"
ROTAS_DIR = os.path.join(MESTRADO, "Tese", "rotas_quadradas")
PIPELINE = os.path.join(os.path.expanduser("~"), "MESTRADO_REPOS", "CODIGOS", "visual-odometry")   # codigo oficial (nao a worktree)
SELETOR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DADOS = os.path.join(SELETOR, "dados")
FIGS = os.path.join(SELETOR, "figuras")

MACHS = ["0.5", "0.8", "1.0", "1.2", "1.5", "1.8", "2.0"]
# Pool de descritores do seletor: uma variante por algoritmo (neurais em GPU).
POOL = ["ORB", "AKAZE", "SIFT", "SUPERPOINT_GPU", "LOFTR_GPU", "MATCHFORMER_GPU"]
# 2026-12-18: ALIKED/DISK (+LightGlue), rodados so no branch, em results/_seletor/<tag>.
# Entram no pool com SELETOR_POOL8=1; os arquivos de dados ganham o sufixo _8.
NOVOS = ["ALIKED_GPU", "DISK_GPU"]
POOL8 = os.environ.get("SELETOR_POOL8") == "1"
if POOL8:
    POOL = POOL + NOVOS
SUF = "_8" if POOL8 else ""
CURTO = {"ORB": "ORB", "AKAZE": "AKAZE", "SIFT": "SIFT", "SUPERPOINT_GPU": "SP",
         "LOFTR_GPU": "LoFTR", "MATCHFORMER_GPU": "MF", "ALIKED_GPU": "ALIKED", "DISK_GPU": "DISK"}
GEOD = Geod(ellps="WGS84")


def _csv_resultado(pasta_tag):
    fs = glob.glob(os.path.join(pasta_tag, "resultados_*.csv"))
    return fs[0] if fs else None


def _pasta_imagens(base):
    for sub in ("frames/Resized_clean", "frames/Resized", "Resized"):
        p = os.path.join(base, sub)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(base)


def celulas():
    """Lista de 'celulas' (sequencias) com GT, imagens e pasta de resultados.

    fonte: CAMPANHA (rota quadrada, 7 Machs), SOBREP (Mach 0.5 reamostrado 1:N,
    N=5..10, sobreposicao 49->~0 %), ALTITUDE (reta, 4 altitudes x N=1..4).
    """
    out = []
    for rota in ("FLORESTA", "URBANO"):
        for m in MACHS:
            b = os.path.join(ROTAS_DIR, rota, f"mach_{m}")
            out.append(dict(fonte="CAMPANHA", rota=rota, sub=f"M{m}", base=b,
                            gt=os.path.join(b, f"Coord-Heading-Elev_1500_{m}.csv"),
                            res=os.path.join(b, "results")))
        for n in range(5, 11):
            b = os.path.join(ROTAS_DIR, rota, "_estudo_sobreposicao", f"sub{n}")
            out.append(dict(fonte="SOBREP", rota=rota, sub=f"N{n}", base=b,
                            gt=os.path.join(b, "gt.csv"), res=os.path.join(b, "results")))
    # URBANO (rumo 90, 130 quadros) capturado e rodado em 2026-10-16; incluido em 2026-12-18
    for rota in ("FLORESTA", "URBANO"):
        for h in (1000, 1500, 2250, 3000):
            for n in (1, 2, 3, 4):
                b = os.path.join(ROTAS_DIR, rota, "_estudo_altitude_reta", f"alt{h}", f"sub{n}")
                out.append(dict(fonte="ALTITUDE", rota=rota, sub=f"H{h}N{n}", base=b,
                                gt=os.path.join(b, "gt.csv"), res=os.path.join(b, "results")))
    for c in out:
        c["id"] = f"{c['fonte']}/{c['rota']}/{c['sub']}"
    return out


def carregar_celula(c, pool=POOL):
    """DataFrame longo (par x descritor) de uma celula; None se faltar algum descritor."""
    dfs = []
    for tag in pool:
        f = _csv_resultado(os.path.join(c["res"], "_seletor" if tag in NOVOS else "", tag))
        if f is None:
            return None
        d = pd.read_csv(f)
        d["DESC"] = tag
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    n = df.groupby("DESC")["IMG"].count()
    if n.nunique() != 1:          # algum descritor pulou pares -> nao alinhavel
        return None
    df["CELULA"] = c["id"]
    return df


def ler_gt(c):
    g = pd.read_csv(c["gt"])
    return g["Lat"].to_numpy(float), g["Long"].to_numpy(float), g["Proa"].to_numpy(float)


def replay(lat, lon, proa, yaw_est, dist_est, dist_real, filtrado=None):
    """Integra a trajetoria a partir de incrementos por par (vetores de tamanho n-1).

    Devolve (erro_final_m, erro_por_quadro, lat_est, lon_est)."""
    n = len(yaw_est)
    la, lo = np.empty(n + 1), np.empty(n + 1)
    la[0], lo[0] = lat[0], lon[0]
    psi = float(proa[0])
    for i in range(n):
        y = 0.0 if (filtrado is not None and filtrado[i]) else yaw_est[i]
        psi = (psi + y) % 360.0            # YAW_EST = -yaw_delta
        d = dist_real[i] if i == 0 else dist_est[i]   # GPS_SEED no par 0
        lo[i + 1], la[i + 1], _ = GEOD.fwd(lo[i], la[i], psi, d)
    _, _, e = GEOD.inv(lon[1:n + 1], lat[1:n + 1], lo[1:], la[1:])
    return float(e[-1]), e, la, lo


def matriz(df, col):
    """(pares x descritores) de uma coluna, na ordem de POOL presente em df."""
    p = df.pivot(index="IMG", columns="DESC", values=col)
    return p[[d for d in POOL if d in p.columns]]
