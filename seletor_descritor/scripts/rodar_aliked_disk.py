# -*- coding: utf-8 -*-
"""
Roda ALIKED + LightGlue e DISK + LightGlue em todas as celulas do seletor
(dados.celulas(): CAMPANHA 14, SOBREP 12, ALTITUDE 32), para ampliar o pool.

Usa o pipeline DESTA worktree (detectors.py com AlikedDetector/DiskDetector),
nunca o oficial. Configuracao identica a Tese/campanha_ofat_v2.py:
yaw_filter DESLIGADO (FILTRO_OFF), map matching desligado, camera R.CAMERA,
device auto (GPU), semente GPS no 1o par (padrao do pipeline). So o detector
muda. Protocolo dos descritores com LightGlue igual ao do SuperPoint na OFAT v2:
orcamento comum de 10 000 pontos (max_num_keypoints), LightGlue modo completo
(depth_confidence=-1, width_confidence=-1), demais parametros no padrao da
biblioteca (ALIKED aliked-n16, detection_threshold 0.2, nms_radius 2; DISK
pesos 'depth', nms 5, threshold 0; redimensionamento interno do LightGlue
para 1024 px, como no SuperPoint).

Saida: <celula res>/_seletor/{ALIKED_GPU,DISK_GPU}/resultados_{DET}.csv
(prefixo "_" -> nao casa com ^([A-Z]+)(?:_(GPU|CPU))?$, armadilha 5).
Celula concluida = arquivo _completo.json ao lado do CSV; o runner pula essas
celulas (retomavel). Um descritor por vez, sequencial (TEMPO(s) comparavel).

Uso:
    python rodar_aliked_disk.py --sanity 20            # 20 pares de CAMPANHA/FLORESTA/M1.0, saida no scratch
    python rodar_aliked_disk.py                        # tudo (ALIKED, depois DISK)
    python rodar_aliked_disk.py --detector DISK --filtro CAMPANHA/URBANO
    python rodar_aliked_disk.py --resumo
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

AQUI = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(AQUI, "..", ".."))
if WORKTREE not in sys.path:
    sys.path.insert(0, WORKTREE)
if AQUI not in sys.path:
    sys.path.insert(1, AQUI)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

import detectors as D                                # noqa: E402
import rodar_experimentos as R                       # noqa: E402
from main import montar_config                       # noqa: E402
from odometria_visual import OdometriaVisual          # noqa: E402
import dados                                         # noqa: E402

assert os.path.dirname(os.path.abspath(D.__file__)) == WORKTREE, D.__file__
assert os.path.dirname(os.path.abspath(R.__file__)) == WORKTREE, R.__file__

DETECTORES = ["ALIKED", "DISK"]
ORCAMENTO_PONTOS = 10000                         # = ofat_v2_comum.ORCAMENTO_PONTOS
LIGHTGLUE_PRECISAO = {"depth_confidence": -1, "width_confidence": -1}
FILTRO_OFF = {"min_inlier_ratio": 0.0, "min_confidence": 0.0, "max_initial_frames": -1}
NN_RATIO = 0.8                                   # nao usado por LightGlue (so ORB/AKAZE/SIFT)
MACH_SUB = {"CAMPANHA": None, "SOBREP": 0.5, "ALTITUDE": 1.0}   # mach so p/ cor do KML


def tag_de(det):
    return f"{det}_GPU"


def det_params(det):
    p = {det.lower(): {"max_num_keypoints": ORCAMENTO_PONTOS,
                       "lightglue": dict(LIGHTGLUE_PRECISAO)}}
    return {**p, **R._MATCHFORMER_PARAMS}


def mach_de(c):
    if c["fonte"] == "CAMPANHA":
        return float(c["sub"][1:])
    n = int(c["sub"].split("N")[-1])
    return MACH_SUB[c["fonte"]] * n


def _retry(fn, *a, tentativas=5, **k):
    for t in range(tentativas):
        try:
            return fn(*a, **k)
        except (OSError, PermissionError):
            if t == tentativas - 1:
                raise
            time.sleep(2 + 3 * t)


def checar_alinhamento(img_dir, csv_path):
    final = sorted(x for x in _retry(os.listdir, img_dir) if x.endswith(".png"))
    esperado = [str(x).strip() for x in _retry(pd.read_csv, csv_path)["File"]]
    if final != esperado:
        raise RuntimeError(f"Desalinhado: {img_dir} ({len(final)} png) != {csv_path} "
                           f"({len(esperado)} linhas)")
    return len(final)


def pasta_saida(c, det):
    return os.path.join(c["res"], "_seletor", tag_de(det))


def rodar(base, img_dir, gt, saida_abs, det, mach):
    cfg = {
        "detector": det, "device": "auto", "mach": mach,
        "paths": {"base_path": base, "images": img_dir, "ground_truth": gt,
                  "output": saida_abs, "map_tif": "."},
        "camera": R.CAMERA,
        "detector_params": det_params(det),
        "matcher": {"nn_match_ratio": NN_RATIO},
        "display": {"show_plot": False, "show_images": False, "print_console": False},
        "map_matching": {"enabled": False},
        "pipeline": {"yaw_filter": dict(FILTRO_OFF)},
    }
    ov = OdometriaVisual(montar_config(cfg))
    ov.executar()
    n_ref = getattr(ov.detector_odometria, "n_refeitos", 0)
    del ov
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return os.path.join(saida_abs, f"resultados_{det}.csv"), n_ref


def stats(csv):
    d = pd.read_csv(csv)
    e, dist = float(d["ERRO_ACUM(m)"].iloc[-1]), float(d["DIST_REAL"].sum())
    err_rot = np.abs((d["YAW_EST"] - d["YAW_REAL"] + 180) % 360 - 180)
    return dict(n_pares=len(d), erro_m=e, dist_m=dist, erro_rel_pct=100 * e / dist,
                inliers_med=float(d["INLIERS"].median()), kpt_med=float(d["KPT1"].median()),
                s_por_quadro_med=float(d["TEMPO(s)"].median()),
                erro_yaw_med_deg=float(err_rot.median()))


def sanity(det, n_pares):
    c = next(x for x in dados.celulas() if x["id"] == "CAMPANHA/FLORESTA/M1.0")
    img_src = dados._pasta_imagens(c["base"])
    gt = pd.read_csv(c["gt"]).iloc[: n_pares + 1]
    tmp = os.path.join(os.environ.get("SANITY_DIR", tempfile.gettempdir()), f"sanity_{det}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "Resized"))
    for f in gt["File"]:
        shutil.copy2(os.path.join(img_src, str(f).strip()), os.path.join(tmp, "Resized"))
    gt.to_csv(os.path.join(tmp, "gt.csv"), index=False, float_format="%.8f")
    checar_alinhamento(os.path.join(tmp, "Resized"), os.path.join(tmp, "gt.csv"))
    csv, n_ref = rodar(tmp, "Resized", "gt.csv", os.path.join(tmp, "out"), det, 1.0)
    d = pd.read_csv(csv)
    cols = ["IMG", "KPT1", "KPT2", "MATCHES", "INLIERS", "YAW_EST", "YAW_REAL",
            "DIST_EST", "DIST_REAL", "TEMPO(s)", "ERRO_ACUM(m)"]
    print(d[cols].round(3).to_string(index=False))
    print(f"[{det}] {stats(csv)} | casamentos refeitos: {n_ref}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", nargs="+", default=DETECTORES, choices=DETECTORES)
    ap.add_argument("--filtro", nargs="+", help="prefixos de id de celula (ex.: CAMPANHA/URBANO)")
    ap.add_argument("--sanity", type=int, metavar="N_PARES")
    ap.add_argument("--resumo", action="store_true")
    args = ap.parse_args()

    if args.sanity:
        for det in args.detector:
            sanity(det, args.sanity)
        return 0

    cels = dados.celulas()
    if args.filtro:
        cels = [c for c in cels if any(c["id"].startswith(f) for f in args.filtro)]

    if args.resumo:
        return resumo(cels, args.detector)

    combos = [(det, c) for det in args.detector for c in cels]
    t0, erros, feitos = time.time(), [], 0
    print(f"ALIKED/DISK | {len(combos)} execucoes | inicio {time.strftime('%Y-%m-%d %H:%M:%S')}",
          flush=True)
    for k, (det, c) in enumerate(combos, 1):
        out = pasta_saida(c, det)
        marca = os.path.join(out, "_completo.json")
        if os.path.isfile(marca):
            print(f"[{k}/{len(combos)}] {c['id']}/{tag_de(det)} ja concluida, pulando", flush=True)
            continue
        ti = time.time()
        print(f"[{k}/{len(combos)}] {c['id']}/{tag_de(det)} | decorrido "
              f"{(ti - t0) / 60:.1f} min", flush=True)
        try:
            img_dir = dados._pasta_imagens(c["base"])
            nq = checar_alinhamento(img_dir, c["gt"])
            csv, n_ref = rodar(c["base"], img_dir, c["gt"], out, det, mach_de(c))
            s = stats(csv)
            s.update(celula=c["id"], tag=tag_de(det), n_quadros=nq, pares_pulados=nq - 1 - s["n_pares"],
                     casamentos_refeitos=n_ref, wall_s=time.time() - ti,
                     fim=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(marca, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=1)
            feitos += 1
            print(f"   OK {s['n_pares']}/{nq - 1} pares | rel {s['erro_rel_pct']:.3f}% | "
                  f"inliers med {s['inliers_med']:.0f} | {s['s_por_quadro_med']:.3f} s/q | "
                  f"refeitos {n_ref} | {time.time() - ti:.0f} s", flush=True)
        except Exception as ex:                       # noqa: BLE001
            print(f"   ERRO: {ex}", flush=True)
            traceback.print_exc()
            erros.append(f"{c['id']}/{tag_de(det)}")
    print(f"\nFIM | {feitos} feitas agora, {len(erros)} erros | {(time.time() - t0) / 60:.1f} min",
          flush=True)
    for e in erros:
        print(f"  x {e}", flush=True)
    resumo(cels, args.detector)
    return 1 if erros else 0


def resumo(cels, dets):
    linhas = []
    for det in dets:
        for c in cels:
            marca = os.path.join(pasta_saida(c, det), "_completo.json")
            if os.path.isfile(marca):
                with open(marca, encoding="utf-8") as f:
                    linhas.append(json.load(f))
    if not linhas:
        print("nenhuma celula concluida")
        return 0
    df = pd.DataFrame(linhas)
    saida = os.path.join(dados.DADOS, "aliked_disk_resumo.csv")
    df.to_csv(saida, index=False, float_format="%.4f")
    print(df.groupby("tag").agg(celulas=("celula", "count"), s_q_med=("s_por_quadro_med", "median"),
                                pulados=("pares_pulados", "sum"),
                                refeitos=("casamentos_refeitos", "sum")).to_string())
    print(f"[OK] {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
