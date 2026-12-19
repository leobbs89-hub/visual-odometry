"""
!!! AVISO DE GEOMETRIA FISICAMENTE INVIAVEL (registrado em 2026-08-23) !!!

Este script usa `radius = side_m * 0.10` — raio FIXO, independente da
velocidade. Para CHAMPAIGN_GRANDE (lado 10.0 km -> raio 1000 m, Mach 1.0,
altitude 1500 m) isso da aceleracao lateral de 112 m/s2, ou seja
**11.5 g** — impossivel para qualquer aeronave.

O dataset gerado por este script JA FOI CAPTURADO e seus resultados estao
documentados; por isso o script nao foi alterado. Mas **nao regere rotas com
ele sem antes dimensionar o raio pelo fator de carga**, como faz
`Tese/rotas_quadradas/gerar_rotas_quadradas.py`:

    a_lat = sqrt(n^2 - 1) * g
    r     = v_max^2 / a_lat
    lado  = 2*r + reta_entre_curvas

Ver "Raio dimensionado por fator de carga" no CLAUDE.md raiz. A geometria de
raio fixo produzia colapsos de rastreamento em alta velocidade que se
revelaram ARTEFATO da rota, e nao propriedade dos descritores.
"""

"""
Geração da rota quadrada CHAMPAIGN_GRANDE -- variante de criar_rota_champaign.py
com lado 10km (igual FLORESTA/URBANO), pra corrigir curvas fechadas demais.

Histórico do lado: originalmente 6km (~3x a rota original de 2.2km), motivado
por dar mais espaço ao módulo de map matching se recuperar de deriva entre
correções (achado "Com MM pior que Sem MM" documentado em CLAUDE.md desta
pasta). Alterado para 10km em 2026-08-04 por um motivo diferente e mais
fundamental: o raio de curva é 10% do lado (generate_square_route), e o arco
de 90° é percorrido em arc_len/speed_ms segundos. Na rota original (2.2km,
raio 220m) isso dá ~1s -- a curva inteira cabe em 1-2 frames capturados a
1 Hz, com mudança de proa de até 84° num único passo. Testado em CHAMPAIGN/
mach_1.0: SuperPoint+LightGlue colapsa nesses frames (8-18 inliers, erro
final >5000m) mesmo depois de um OFAT de detection_threshold/nms_radius;
AKAZE tolera por ter 3-5x mais keypoints brutos. Com 6km isso já melhorava
para ~2.8s (~3 frames), mas ainda aquém do que FLORESTA/URBANO usam (raio
1000m -> ~4.7s -> ~5 frames, medido diretamente no CSV de FLORESTA/mach_1.0).
10km iguala essa folga.

Mesmo local (borda de Champaign-Urbana, IL), mesma altitude/câmera/mach --
só o lado do quadrado muda. A cobertura NAIP/ESRI para a bbox de 10km ainda
não foi checada (a verificação antiga era para 6km) -- rodar
verificar_cobertura_naip.py e/ou baixar_mapa_esri.py com margem generosa
antes do teste de map matching, depois que a rota for voada.

Saída em pasta separada (CHAMPAIGN_GRANDE) para não sobrescrever a rota de
8.8km já validada em CHAMPAIGN/. A captura antiga de 6km (640x700, pré-fix de
georreferência) foi arquivada em mach_1.0/_obsoleto_6km_640x700/.

Fluxo (mesmo processo manual de criar_rota_champaign.py):
    1. Rodar este script -> gera CSV + KML em mach_X/ (já feito em 2026-08-04).
    2. Abrir KML_tour_*.kml no Google Earth Pro, gravar o voo em janela
       640x800 (mesma convenção do resto do dataset — ver CLAUDE.md raiz),
       salvar os frames em mach_X/frames/. Rota ~4.5x maior que a original ->
       proporcionalmente mais frames (mesmo FPS=1) -> captura manual mais
       longa (116 waypoints, ~114 frames esperados).
    3. Rodar este script de novo para gerar mach_X/frames/Resized/.
    4. Baixar um mapa base (ESRI recomendado, baixar_mapa_esri.py) cobrindo a
       bbox de 10km + margem generosa (ver Fase 6/7 do reprocessamento
       640x800 para o padrão de margem usado, >=3000m).
"""

import os
import sys
from pathlib import Path

import numpy as np
import requests
import cv2
from pyproj import Geod
from ambiance import Atmosphere

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (gerar_tour_kml, gerar_pontos_kml, interpolar_waypoints,
                   recortar_para_dataset, GE_PRIMEIRO_FRAME_VALIDO)
from criar_rota_champaign import (
    generate_square_route, calculate_fov, get_elevation, gerar_resized,
    reconciliar_df_com_frames,
)

# ==========================================
# CONFIGURAÇÕES GERAIS (iguais à rota original)
# ==========================================
ALTITUDE   = 1500
TILT       = 0
MACH       = 1.0
FPS        = 1

H_FOV      = 60
SENSOR_PX  = 640

# ==========================================
# PASTAS DE TRABALHO (pasta separada da rota de 8.8km)
# ==========================================
BASE_ROTA  = r"C:\Users\bbs_l\OneDrive\Leandro\ITA\MESTRADO\Tese\rotas_quadradas\CHAMPAIGN_GRANDE"
ROUTE_DIR  = os.path.join(BASE_ROTA, f"mach_{MACH}")
IMAGE_DIR  = os.path.join(ROUTE_DIR, "frames")
OUTPUT_DIR = ROUTE_DIR

# ==========================================
# CONFIGURAÇÕES DA ROTA QUADRADA
# ==========================================
SQUARE_START           = (-88.190, 40.085)  # mesmo ponto de partida da rota original
SQUARE_INITIAL_HEADING = 0
# 10.0 (era 6.0) — igual ao lado de FLORESTA/URBANO. Motivo (2026-08-04): o raio de
# curva é 10% do lado (generate_square_route), e o arco de 90° é percorrido em
# arc_len/speed_ms segundos. Com 2.2km (rota original) isso dá ~1s (raio 220m) —
# a curva inteira cabe em 1-2 frames capturados a 1 Hz, mudança de proa de até 84°
# em um único passo. SuperPoint+LightGlue colapsa nesses frames (poucos matches,
# 8-18 inliers) mesmo após OFAT de detection_threshold/nms_radius — AKAZE tolera
# por ter 3-5x mais keypoints brutos. Com 6km (SQUARE_SIDE_KM anterior) o arco já
# melhora para ~2.8s (~3 frames), mas ainda aquém do que FLORESTA/URBANO usam
# (raio 1000m -> ~4.7s -> ~5 frames, medido diretamente no CSV de FLORESTA/mach_1.0).
# 10km iguala essa folga. Ver Tese/rotas_quadradas/CHAMPAIGN/ e
# map_matching_naip/CLAUDE.md para o histórico do colapso do SuperPoint em CHAMPAIGN.
SQUARE_SIDE_KM         = 10.0
SQUARE_TURN_DIRECTION  = 1
SQUARE_N_CURVE_POINTS  = 30


if __name__ == "__main__":
    os.makedirs(ROUTE_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    atmos          = Atmosphere(ALTITUDE)
    speed_of_sound = float(atmos.speed_of_sound[0])
    speed_ms       = MACH * speed_of_sound

    print(f"Altitude: {ALTITUDE} m | Mach: {MACH} | v = {speed_ms:.1f} m/s "
          f"(som = {speed_of_sound:.1f} m/s)")
    print(f"Rota: {ROUTE_DIR}\n")

    print("Gerando rota...")
    waypoints = generate_square_route(
        start_lon       = SQUARE_START[0],
        start_lat       = SQUARE_START[1],
        initial_heading = SQUARE_INITIAL_HEADING,
        side_km         = SQUARE_SIDE_KM,
        turn_direction  = SQUARE_TURN_DIRECTION,
        speed_ms        = speed_ms,
        n_curve_points  = SQUARE_N_CURVE_POINTS,
        altitude        = ALTITUDE,
        tilt            = TILT,
    )
    dur_total = sum(w["duration"] for w in waypoints)
    print(f"  Waypoints : {len(waypoints)}")
    print(f"  Duração   : {dur_total:.1f} s  ({dur_total/60:.2f} min)")
    print(f"  Perímetro : {4 * SQUARE_SIDE_KM:.1f} km")

    print("Interpolando coordenadas...")
    df = interpolar_waypoints(waypoints, speed_ms, fps=FPS, altitude=ALTITUDE)
    print(f"  Amostras  : {len(df)}")

    elevations   = get_elevation(df["Lat"].tolist(), df["Long"].tolist())
    df["Altura"] = ALTITUDE - np.array(elevations)

    tour_file = os.path.join(ROUTE_DIR, f"KML_tour_{ALTITUDE}_{MACH}.kml")
    gerar_tour_kml(df, tour_file, ALTITUDE, MACH)

    path_file = os.path.join(ROUTE_DIR, f"KML_path_{ALTITUDE}_{MACH}.kml")
    gerar_pontos_kml(df, path_file, ALTITUDE, MACH)

    df_ds = recortar_para_dataset(df)
    print(f"  Dataset   : {len(df_ds)} amostras (descartadas as "
          f"{GE_PRIMEIRO_FRAME_VALIDO} primeiras: o Movie Maker grava o render "
          f"de t=0 duas vezes e nunca salva t=1)")

    escritos, faltando = gerar_resized(IMAGE_DIR, IMAGE_DIR, list(df_ds["File"]))
    if escritos:
        df_ds = reconciliar_df_com_frames(df_ds, faltando)

    csv_file = os.path.join(ROUTE_DIR, f"Coord-Heading-Elev_{ALTITUDE}_{MACH}.csv")
    df_ds.to_csv(csv_file, index=False, float_format="%.8f")
    print(f"[CSV]       {csv_file}  ({len(df_ds)} linhas)")

    calculate_fov(df_ds, altitude=ALTITUDE, h_fov=H_FOV, sensor_px=SENSOR_PX)

    print("\nProcesso concluído!")
    print(f"\nPróximo passo: abra {tour_file} no Google Earth Pro, confira a área,")
    print(f"grave o voo e salve os frames PNG em: {IMAGE_DIR}")
    print(f"Depois rode este script de novo para gerar Resized/.")
