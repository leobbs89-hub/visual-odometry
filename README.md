# 🛩️ Odometria Visual Monocular

Pipeline em Python para estimativa de trajetória de câmera a partir de sequências de imagens aéreas (drone/UAV), com comparação contra dados GPS de referência.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20GPU-orange?logo=pytorch)
![Licença](https://img.shields.io/badge/Licença-MIT-lightgrey)

---

## Detectores suportados

| Detector | Tipo | Dependência |
|---|---|---|
| **ORB** | Clássico | OpenCV (incluso) |
| **AKAZE** | Clássico | OpenCV (incluso) |
| **SIFT** | Clássico | OpenCV (incluso) |
| **SuperPoint + LightGlue** | Rede neural | torch + [LightGlue](https://github.com/cvg/LightGlue) |
| **LoFTR** | Rede neural | torch + kornia |
| **MatchFormer** | Rede neural | torch + [MatchFormer](https://github.com/InSAI-Lab/MatchFormer) + checkpoint pré-treinado |

> Os detectores neurais **funcionam em CPU** — GPU acelera mas não é obrigatória.
>
> **MatchFormer** exige um checkpoint pré-treinado baixado manualmente (não vem com o clone do repositório) — ver [Checkpoint do MatchFormer](#checkpoint-do-matchformer).

---

## Estrutura do projeto

```
├── main.py                  # Ponto de entrada + parsing do config.yaml
├── odometria_visual.py      # Classe OdometriaVisual — todo o pipeline
├── detectors.py             # Detectores/matchers (ORB, AKAZE, SIFT, SuperPoint, LoFTR, MatchFormer)
├── map_matching.py          # MapMatchingMixin — localização absoluta via GeoTIFF
├── utils.py                 # Funções puras: KML, geração de rota
├── criar_rota_quadrado.py   # Geração de rota quadrada simulada + CSV/KML
├── rodar_experimentos.py    # Automação de baterias de experimentos (rotas × machs × detectores)
├── otimizar_descritores.py  # Sweep OFAT de parâmetros por descritor (rotas de 2 frames)
├── config.yaml              # Parâmetros editáveis (caminhos, câmera, detector)
├── requirements.txt         # Dependências base (ORB e AKAZE)
├── requirements-neural.txt  # Dependências extras para redes neurais
├── install.sh               # Instalação automática Linux/macOS
└── install.bat              # Instalação automática Windows
```

---

## Instalação

### Linux / macOS

```bash
# 1. Clonar o repositório
git clone https://github.com/leobbs89-hub/visual-odometry.git
cd visual-odometry

# 2. Instalar — apenas ORB e AKAZE
bash install.sh

# 2. Ou com detectores neurais (CPU ou GPU automático)
bash install.sh --neural
```

### Windows

```bat
REM 1. Clonar o repositório
git clone https://github.com/leobbs89-hub/visual-odometry.git
cd visual-odometry

REM 2. Instalar — apenas ORB e AKAZE
install.bat

REM 2. Ou com detectores neurais
install.bat --neural
```

O script cria automaticamente um `.venv`, instala as dependências e clona os repositórios necessários do GitHub (LightGlue e MatchFormer).

### Instalação manual

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate.bat

pip install -r requirements.txt

# Opcional — para detectores neurais
pip install -r requirements-neural.txt
git clone https://github.com/cvg/LightGlue.git && pip install -e LightGlue/
git clone https://github.com/InSAI-Lab/MatchFormer.git
```

### Checkpoint do MatchFormer

Diferente de SuperPoint e LoFTR (que baixam pesos pré-treinados automaticamente), o MatchFormer **não carrega nenhum checkpoint por padrão** — é preciso baixar manualmente, ou o modelo roda com pesos aleatórios (não representativo do método).

```bash
pip install gdown
python -c "
import gdown, os
files = gdown.download_folder(
    url='https://drive.google.com/drive/folders/1JSnoQMfr32eoIXwJ1gpwUaPKv4kjdqJ7',
    skip_download=True)
alvo = next(f for f in files if f.path == 'outdoor-large-LA.ckpt')
os.makedirs('MatchFormer/weights', exist_ok=True)
gdown.download(id=alvo.id, output='MatchFormer/weights/outdoor-large-LA.ckpt')
"
```

Variante recomendada para imagens aéreas/exteriores: **`outdoor-large-LA.ckpt`** (backbone LA, treinado em cenas outdoor). Aponte o caminho em `config.yaml`:

```yaml
detector_params:
  matchformer:
    backbone_type: largela   # precisa bater com o checkpoint escolhido
    ckpt_path: "MatchFormer/weights/outdoor-large-LA.ckpt"
```

---

## Configuração

Edite o arquivo **`config.yaml`**:

```yaml
paths:
  base_path: "C:/Users/usuario/dados"   # use / mesmo no Windows
  images:       "sequencia/Resized"
  ground_truth: "Codigos/ground_truth.csv"
  output:       "Resultados"
  map_tif:      "Codigos/mapa.tif"

camera:
  width: 640
  height: 640
  h_fov: 71.56   # graus
  v_fov: 71.56

detector: ORB   # ORB | AKAZE | SIFT | SUPERPOINT | LOFTR | MATCHFORMER
device: auto    # auto | cpu | cuda
```

---

## Uso

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\activate.bat

python main.py                                   # config padrão
python main.py --detector AKAZE                  # troca detector sem editar YAML
python main.py --detector SUPERPOINT             # rede neural em CPU
python main.py --detector SUPERPOINT --device cpu
python main.py --config experimentos/config_loftr.yaml
```

---

## Formato do CSV de ground truth

| Coluna | Descrição |
|---|---|
| `Lat` | Latitude em graus decimais |
| `Long` | Longitude em graus decimais |
| `Altura` | Altitude AGL em metros (usada para calcular GSD) |
| `Proa` | Heading/yaw em graus (0–360) |

---

## Saídas

Salvas em `paths.output`:

| Arquivo | Conteúdo |
|---|---|
| `resultados_<DETECTOR>.csv` | Métricas por frame: keypoints, matches, erro acumulado, tempo |
| `trajetoria_real.kml` | Ground truth para Google Earth |
| `trajetoria_estimada_<DETECTOR>.kml` | Trajetória estimada para Google Earth |

---

## Geração de rota simulada

O script `criar_rota_quadrado.py` gera uma sequência de imagens sintética para testes,
sem necessidade de voo real.

```powershell
.venv\Scripts\activate.bat
python criar_rota_quadrado.py
```

Saídas geradas em `OUTPUT_DIR` (configurável no topo do script):

| Arquivo | Conteúdo |
|---|---|
| `Coord-Heading-Elev_<ALT>_<MACH>.csv` | Ground truth simulado (Lat, Long, Proa, Altura) |
| `KML_tour_<ALT>_<MACH>.kml` | Tour animado para Google Earth (`gx:Tour`) |
| `KML_path_<ALT>_<MACH>.kml` | Pontos da rota como Placemarks |
| `Resized/` | Recorte quadrado centrado no nadir, sem legenda (`utils.recortar_frame_google_earth`) |

Parâmetros principais no topo do arquivo:

| Variável | Descrição | Padrão |
|---|---|---|
| `ALTITUDE` | Altitude AGL em metros | 1500 |
| `MACH` | Número de Mach | 2.0 |
| `FPS` | Amostras por segundo no CSV | 1 |
| `SQUARE_SIDE_KM` | Lado do quadrado em km | 10 |

> ⚠️ **`criar_rota_quadrado.py` gera geometria fisicamente inviável.** O raio de
> curva é fixo em 10 % do lado, independente da velocidade: com lado de 10 km e
> Mach 2.0 isso exige **55,2 g**. O script foi mantido porque os datasets que ele
> gerou já estão capturados, mas o gerador vigente das rotas da dissertação é
> `Tese/rotas_quadradas/gerar_rotas_quadradas.py`, que **deriva** o raio de um
> limite de fator de carga (`r = v_max² / (sqrt(n²-1)·g)`). Ver o aviso no topo do
> próprio arquivo e a seção "Raio dimensionado por fator de carga" no `CLAUDE.md` raiz.
| `SQUARE_INITIAL_HEADING` | Proa inicial em graus (0=Norte) | 0 |
| `SQUARE_TURN_DIRECTION` | +1 = curvas à direita, -1 = esquerda | 1 |

A velocidade do som é calculada automaticamente pela biblioteca `ambiance` (modelo ICAO)
para a altitude configurada.

### Convenção de captura no Google Earth Pro

Os frames são gravados manualmente pelo Movie Maker do Google Earth Pro a partir do
`KML_tour`. A captura tem duas particularidades que **não são opcionais** — ignorá-las
introduz erro sistemático de georreferência de centenas de metros, invisível nas
métricas usuais:

**1. O recorte tem de ser centrado no nadir.** O viewport gravado é 640×800 e o ponto
principal (a coordenada do CSV, com `tilt=0`) fica na linha 400 — o centro do viewport,
não o centro de um corte pelo topo. Duas faixas de legenda ocupam as linhas 742–753
(atribuição) e 782–792 (marca d'água), o que limita o recorte centrado a lado maior;
usamos **640** (== largura bruta, sem corte horizontal, e múltiplo de 32, exigência de
divisibilidade por 8 do LoFTR/MatchFormer). `utils.recortar_frame_google_earth()` faz isso
e levanta `ValueError` se o frame não tiver as dimensões esperadas.

`fx` **não** depende do recorte (554,2563 px, propriedade da renderização); o que muda é
o FOV coberto pelos pixels restantes. Use `utils.camera_do_recorte()` para obter o bloco
`camera` coerente em vez de repetir os números.

**2. O índice do arquivo é o segundo de voo, a partir de `-000002.png`.** O Movie Maker
grava o render de `t=0` duas vezes (`-000000.png` e `-000001.png` saem byte-idênticos) e
**nunca salva o frame de `t=1`**. Por isso `interpolar_waypoints()` nomeia cada amostra
pelo segundo de voo e `recortar_para_dataset()` descarta as duas primeiras — o dataset
começa em `t=2`, com espaçamento uniforme. O tour KML continua sendo gerado da rota
completa: o voo tem de começar em `t=0`.

> **Ao mudar a resolução de captura, remeça.** As constantes em `utils.py`
> (`FRAME_BRUTO_GE`, `LEGENDA_TOPO_Y`, `FRAME_RECORTE_PX`, `GE_PRIMEIRO_FRAME_VALIDO`)
> foram medidas na janela 640×800 (atualizada 2026-08-04, era 640×700). Os scripts em
> `map_matching_naip/` fazem essa medição
> a partir de poucos frames de teste, correlacionando contra um mapa base georreferenciado:
> `identificar_linha_do_frame.py` (a qual linha do CSV cada bruto corresponde),
> `varredura_lag_captura.py` (lag em frames) e `comparar_fontes_satelite.py`
> (centragem e concordância entre fontes de satélite).

---

## Dependências

### `requirements.txt`

| Pacote | Uso |
|---|---|
| `numpy` | Álgebra linear |
| `opencv-contrib-python` | Detecção de features e estimação de pose |
| `matplotlib` | Visualização da trajetória |
| `scipy` | Conversão de matrizes de rotação |
| `pandas` | Leitura do CSV de ground truth |
| `pyproj` | Projeções geodésicas e UTM |
| `geopy` | Distâncias geodésicas |
| `rasterio` | Leitura lazy de GeoTIFF |
| `pyyaml` | Leitura do `config.yaml` |
| `ambiance` | Modelo de atmosfera ICAO (velocidade do som por altitude) |
| `requests` | Consulta à API Open-Elevation para elevação do terreno |

### `requirements-neural.txt`

| Pacote | Uso |
|---|---|
| `torch` + `torchvision` | Inferência para SuperPoint, LoFTR e MatchFormer |
| `kornia` | Implementação do LoFTR |

Para usar GPU NVIDIA, substitua a linha do `torch` pela versão compatível com seu CUDA — veja [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Desenvolvido no contexto

Pesquisa em navegação autônoma de VANTs — Instituto Tecnológico de Aeronáutica (ITA).
