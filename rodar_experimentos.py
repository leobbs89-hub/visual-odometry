"""
Roda todos os experimentos de odometria visual:
  - ORB, AKAZE, SIFT:       1 run por combinação  →  2 rotas × 7 machs × 3 = 42 runs
  - SUPERPOINT, LOFTR:      2 runs (GPU + CPU)    →  2 rotas × 7 machs × 2 × 2 = 56 runs
  Total: 98 runs

Uso:
    python rodar_experimentos.py                    # todas as combinações
    python rodar_experimentos.py --rota FLORESTA    # só FLORESTA
    python rodar_experimentos.py --detector ORB     # só ORB
    python rodar_experimentos.py --rota FLORESTA --detector ORB   # validação
    python rodar_experimentos.py --no-cpu           # pula variantes CPU dos descritores neurais
"""
import sys
import os
import shutil
import time
import traceback
import argparse
from pathlib import Path

import cv2

PIPELINE_DIR = Path(__file__).parent
sys.path.insert(0, str(PIPELINE_DIR))

from main import montar_config
from odometria_visual import OdometriaVisual
from utils import camera_do_recorte, FRAME_RECORTE_PX

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BASE_TESE = Path(r"C:\Users\bbs_l\OneDrive\Leandro\ITA\MESTRADO\Tese\rotas_quadradas")
ROTAS     = ["FLORESTA", "URBANO"]
MACHS     = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
DETECTORS = ["ORB", "AKAZE", "SIFT", "SUPERPOINT", "LOFTR", "MATCHFORMER"]

NEURAL_DETECTORS = {"SUPERPOINT", "LOFTR", "MATCHFORMER"}
# Só estes rodam variante CPU — MatchFormer roda sempre só em GPU (mesmo sem --no-cpu).
CPU_DETECTORS = {"SUPERPOINT", "LOFTR"}
# (tag usada no nome da pasta, device passado ao pipeline)
NEURAL_RUNS = [("GPU", "auto"), ("CPU", "cpu")]
GPU_ONLY_RUNS = [("GPU", "auto")]

# Derivado do recorte vigente (utils.FRAME_RECORTE_PX), não hardcoded — ver
# camera_do_recorte() para o porquê.
CAMERA = camera_do_recorte()

# Parametros adotados pela OFAT v2 (2026-10-01/02; ver Tese/ofat_v2.py e
# Tese/Imagens/otimizacao_descritores_v2/params_adotados.json). Mudancas em
# relacao a OFAT original: par = 1o par de cada rota quadrada a Mach 1.0; o
# numero maximo de pontos NAO e otimizado, e sim um orcamento comum de
# ORCAMENTO_PONTOS para ORB/SIFT/SuperPoint; parametros nao listados ficam no
# padrao da biblioteca; padrao mantido quando fica a menos de 1% do melhor.
# Configuracoes da campanha anterior em rodar_experimentos.py.bak_pre_ofatv2.
ORCAMENTO_PONTOS = 10000

# LightGlue sem poda adaptativa nem parada antecipada: com a configuracao acima,
# o modo adaptativo na GPU devolvia indices de match invalidos ou corrompidos
# (ver detectors.py::SuperPointDetector).
_LIGHTGLUE = {"depth_confidence": -1, "width_confidence": -1}

# OFAT v3 (2026-12-20): varredura do limiar de deteccao ampliada. ORB ganhou fastThreshold
# (antes no padrao, 20), AKAZE desceu o threshold e ganhou o mesmo teto de 10 000 pontos,
# SuperPoint desceu o detection_threshold. Valores anteriores no historico do git.
_DET_PARAMS = {
    "ORB": {
        "FLORESTA": {"orb": {"nfeatures": ORCAMENTO_PONTOS, "scaleFactor": 1.1,
                             "nlevels": 4, "edgeThreshold": 15, "fastThreshold": 5}},
        "URBANO":   {"orb": {"nfeatures": ORCAMENTO_PONTOS, "scaleFactor": 1.1,
                             "nlevels": 8, "edgeThreshold": 15, "fastThreshold": 20}},
    },
    "AKAZE": {
        "FLORESTA": {"akaze": {"threshold": 1e-06, "nOctaves": 4, "nOctaveLayers": 4,
                               "descriptor_channels": 3, "diffusivity": "PM_G2",
                               "max_points": ORCAMENTO_PONTOS}},
        "URBANO":   {"akaze": {"threshold": 1e-06, "nOctaves": 4, "nOctaveLayers": 6,
                               "descriptor_channels": 3, "diffusivity": "PM_G1",
                               "max_points": ORCAMENTO_PONTOS}},
    },
    "SIFT": {
        "FLORESTA": {"sift": {"nfeatures": ORCAMENTO_PONTOS, "contrastThreshold": 0.01,
                              "edgeThreshold": 20, "sigma": 1.2, "nOctaveLayers": 5}},
        "URBANO":   {"sift": {"nfeatures": ORCAMENTO_PONTOS, "contrastThreshold": 0.02,
                              "edgeThreshold": 20, "sigma": 1.6, "nOctaveLayers": 3}},
    },
    "SUPERPOINT": {
        rota: {"superpoint": {"detection_threshold": 1e-05, "nms_radius": 2,
                              "max_num_keypoints": ORCAMENTO_PONTOS,
                              "lightglue": dict(_LIGHTGLUE)}}
        for rota in ("FLORESTA", "URBANO")
    },
    "LOFTR": {
        rota: {"loftr": {"pretrained": "outdoor"}} for rota in ("FLORESTA", "URBANO")
    },
}

# Teste da razao de Lowe (so detectores classicos), por descritor e rota.
_NN_RATIO = {
    "ORB":   {"FLORESTA": 0.9, "URBANO": 0.9},
    "AKAZE": {"FLORESTA": 0.9, "URBANO": 0.9},
    "SIFT":  {"FLORESTA": 0.9, "URBANO": 0.8},
}

# Parâmetros do estudo de map matching (Fase 7): SUPERPOINT como detector
# absoluto, com os valores que deram MAP_OK 100% em CHAMPAIGN (ver
# map_matching_naip/CLAUDE.md, seção "Fix do 'runaway': busca de ângulo").
# map_tif é relativo a paths.base_path (mach_X/), por isso "../map_esri.tif".
MAP_MATCHING_PARAMS = {
    "enabled":                 True,
    "absolute_detector":       "SUPERPOINT",
    "interval":                1,
    "roi_margin_factor":       1.3,
    "scale_search_step":       0.05,
    "angle_search_range_deg":  30.0,
    "angle_search_candidates": 5,
}
MAP_TIF_RELATIVO = "../map_esri.tif"

_MATCHFORMER_PARAMS = {
    "matchformer": {
        "backbone_type":           "largela",
        "ckpt_path":               "MatchFormer/weights/outdoor-large-LA.ckpt",
        "resolution":              [8, 2],
        "fine_window_size":        5,
        "fine_concat_coarse_feat": True,
        "coarse": {"d_model": 256, "d_ffn": 256},
        "fine":   {"d_model": 128, "d_ffn": 128},
        "match_coarse": {
            "thr":                  0.2,
            "border_rm":            0,
            "match_type":           "dual_softmax",
            "dsmax_temperature":    0.1,
            "train_coarse_percent": 0.2,
            "train_pad_num_gt_min": 200,
        },
    }
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ms(mach: float) -> str:
    return str(mach)


def preparar_pasta_imagens(rota: str, mach: float) -> str:
    """Retorna caminho de imagens, criando Resized_clean se houver extras."""
    frames_dir    = BASE_TESE / rota / f"mach_{ms(mach)}" / "frames"
    resized_clean = frames_dir / "Resized_clean"
    resized       = frames_dir / "Resized"

    if resized_clean.exists():
        # Resized_clean é uma CÓPIA de Resized/ — se o recorte mudou (ex.: a
        # troca de 640 descentrado para 576 centrado no nadir, 2026-08-03), a
        # cópia antiga fica obsoleta e seria usada silenciosamente, desfazendo
        # a correção. Reconstrói quando as dimensões não batem com o recorte
        # vigente.
        amostra = next((f for f in sorted(os.listdir(resized_clean))
                        if f.endswith(".png")), None)
        img = cv2.imread(str(resized_clean / amostra)) if amostra else None
        if img is not None and img.shape[:2] == (FRAME_RECORTE_PX, FRAME_RECORTE_PX):
            return str(resized_clean)
        print(f"  Resized_clean com recorte obsoleto "
              f"({'vazia' if img is None else f'{img.shape[1]}x{img.shape[0]}'}, "
              f"esperado {FRAME_RECORTE_PX}x{FRAME_RECORTE_PX}) — reconstruindo...")
        # Esvazia o conteúdo mas PRESERVA a pasta: rmtree() falha com
        # PermissionError no rmdir final nestas pastas sincronizadas pelo
        # OneDrive, e a repopulação logo abaixo não precisa da pasta removida.
        for f in os.listdir(resized_clean):
            if f.endswith(".png"):
                os.remove(resized_clean / f)

    all_pngs   = [f for f in os.listdir(resized) if f.endswith(".png")]
    clean_pngs = [f for f in all_pngs if f.startswith("-")]
    extra_pngs = [f for f in all_pngs if not f.startswith("-")]

    if extra_pngs:
        print(f"  Criando Resized_clean ({len(extra_pngs)} extras excluídos)...")
        os.makedirs(resized_clean, exist_ok=True)
        for f in clean_pngs:
            shutil.copy2(resized / f, resized_clean / f)
        return str(resized_clean)

    return str(resized)


def _det_params_para(detector: str, rota: str) -> dict:
    if detector == "MATCHFORMER":
        return {}
    import copy
    return copy.deepcopy(_DET_PARAMS[detector][rota])


def nn_ratio_para(detector: str, rota: str) -> float:
    return _NN_RATIO.get(detector, {}).get(rota, 0.9)


def montar_cfg(rota: str, mach: float, detector: str,
               device: str, output_folder: str, map_matching: bool = False) -> dict:
    """
    Monta config no formato esperado por montar_config() de main.py.
    output_folder: nome da subpasta dentro de results/ (ex: 'ORB', 'SUPERPOINT_GPU').
    map_matching: se True, ativa o módulo de localização absoluta com
    SUPERPOINT (ver MAP_MATCHING_PARAMS) contra o mapa base ESRI da rota.
    """
    det_params = {**_det_params_para(detector, rota), **_MATCHFORMER_PARAMS}
    if map_matching and detector != "SUPERPOINT":
        # O detector absoluto (SUPERPOINT) precisa dos próprios parâmetros
        # mesmo quando não é o detector principal da odometria.
        det_params.update(_det_params_para("SUPERPOINT", rota))

    return {
        "detector": detector,
        "device":   device,
        "mach":     mach,
        "paths": {
            "base_path":    str(BASE_TESE / rota / f"mach_{ms(mach)}"),
            "images":       preparar_pasta_imagens(rota, mach),
            "ground_truth": f"Coord-Heading-Elev_1500_{ms(mach)}.csv",
            "output":       f"results/{output_folder}",
            "map_tif":      MAP_TIF_RELATIVO if map_matching else ".",
        },
        "camera":          CAMERA,
        "detector_params": det_params,
        "matcher":         {"nn_match_ratio": nn_ratio_para(detector, rota)},
        "display":         {"show_plot": False, "show_images": False, "print_console": True},
        "map_matching":    dict(MAP_MATCHING_PARAMS) if map_matching else {"enabled": False},
    }


def rodar_experimento(rota: str, mach: float, detector: str,
                      device_tag, device: str, map_matching: bool = False) -> str:
    """Roda um experimento. Retorna 'ok' ou 'error'."""
    output_folder = f"{detector}_{device_tag}" if device_tag else detector
    if map_matching:
        output_folder += "_MM"
    tag = f"{rota}/mach_{ms(mach)}/{output_folder}"

    print(f"\n{'='*60}")
    print(f"[RUN] {tag}")
    print(f"{'='*60}")

    try:
        cfg_raw = montar_cfg(rota, mach, detector, device, output_folder,
                             map_matching=map_matching)
        config  = montar_config(cfg_raw)
        OdometriaVisual(config).executar()
        print(f"[OK] {tag}")
        return "ok"
    except Exception:
        print(f"[ERRO] {tag}")
        traceback.print_exc()
        return "error"


def build_combinacoes(rotas, machs, detectors, no_cpu=False, excluir=None,
                      apenas_cpu=False):
    """Retorna lista de (rota, mach, detector, device_tag, device).

    `apenas_cpu` serve para emendar a segunda leva de um sweep partido em duas
    (GPU primeiro, CPU depois) sem refazer o que ja rodou: refazer a parte GPU
    nao seria so desperdicio de tempo, o SuperPoint GPU tem nao-determinismo
    conhecido (ver CLAUDE.md raiz) e os numeros ja reportados poderiam mudar.
    Detectores classicos ficam de fora, porque nao tem variante de device.
    """
    if apenas_cpu:
        neural_runs = [r for r in NEURAL_RUNS if r[0] == "CPU"]
    else:
        neural_runs = [r for r in NEURAL_RUNS if r[0] != "CPU"] if no_cpu else NEURAL_RUNS
    excluir = excluir or set()
    combos = []
    for rota in rotas:
        for mach in machs:
            if f"{rota}/mach_{ms(mach)}" in excluir:
                continue
            for detector in detectors:
                if detector in NEURAL_DETECTORS:
                    runs = neural_runs if detector in CPU_DETECTORS else GPU_ONLY_RUNS
                    for device_tag, device in runs:
                        combos.append((rota, mach, detector, device_tag, device))
                elif not apenas_cpu:
                    combos.append((rota, mach, detector, None, "auto"))
    return combos


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Roda experimentos de odometria visual")
    parser.add_argument("--rota",     choices=ROTAS,     default=None)
    parser.add_argument("--detector", choices=DETECTORS, nargs="+", default=None,
                        help="Um ou mais detectores (ex: --detector ORB AKAZE SIFT)")
    parser.add_argument("--mach",     type=float,        nargs="+", default=None,
                        help="Um ou mais valores de mach (ex: --mach 1.2 1.5)")
    parser.add_argument("--apenas-cpu", action="store_true", dest="apenas_cpu",
                        help="So as variantes CPU dos descritores neurais "
                             "(2a leva de um sweep partido; nao refaz a parte GPU)")
    parser.add_argument("--no-cpu",   action="store_true",
                        help="Para descritores neurais, roda apenas GPU (ignora variante CPU)")
    parser.add_argument("--excluir",  nargs="+", default=[],
                        help="ROTA/mach_X a pular, ex.: --excluir URBANO/mach_1.2")
    parser.add_argument("--map-matching", action="store_true", dest="map_matching",
                        help="Ativa map matching (SUPERPOINT absoluto contra "
                             "ROTA/map_esri.tif); sufixa a pasta de saída com _MM")
    return parser.parse_args()


def main():
    args = parse_args()

    rotas     = [args.rota] if args.rota else ROTAS
    detectors = args.detector if args.detector else DETECTORS
    machs     = args.mach     if args.mach     else MACHS

    combinacoes = build_combinacoes(rotas, machs, detectors, no_cpu=args.no_cpu,
                                     excluir=set(args.excluir),
                                     apenas_cpu=args.apenas_cpu)
    total = len(combinacoes)
    t0    = time.time()
    print(f"Total de runs: {total}")
    print(f"Inicio: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    resultados = {"ok": [], "error": []}

    for i, (rota, mach, detector, device_tag, device) in enumerate(combinacoes, 1):
        label  = f"{rota}/mach_{ms(mach)}/{detector}{'_'+device_tag if device_tag else ''}"
        if args.map_matching:
            label += "_MM"

        t_run = time.time()
        # Progresso com ETA: o sweep completo passa de 10 h e roda destacado,
        # entao o log precisa dizer sozinho onde esta sem ninguem calcular.
        decorrido = t_run - t0
        if i > 1:
            eta = decorrido / (i - 1) * (total - i + 1)
            eta_txt = f" | ETA {eta/3600:.1f} h"
        else:
            eta_txt = ""
        print(f"\n[{i}/{total}] ({100*i/total:.0f}%) {label} "
              f"| decorrido {decorrido/60:.1f} min{eta_txt}", flush=True)

        status = rodar_experimento(rota, mach, detector, device_tag, device,
                                   map_matching=args.map_matching)
        resultados[status].append(label)
        print(f"[{i}/{total}] {status.upper()} {label} "
              f"em {time.time()-t_run:.1f} s", flush=True)

    print(f"\n{'='*60}")
    print("RESUMO FINAL")
    print(f"{'='*60}")
    print(f"Tempo total: {(time.time()-t0)/3600:.2f} h")
    print(f"OK:    {len(resultados['ok'])}")
    print(f"Erros: {len(resultados['error'])}")

    if resultados["error"]:
        print("\nFalharam:")
        for r in resultados["error"]:
            print(f"  ✗ {r}")


if __name__ == "__main__":
    main()
