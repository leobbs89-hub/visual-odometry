# OFAT v2 — relatório

Par: 2 primeiros quadros de cada rota quadrada, Mach 1.0. Orçamento comum de pontos (ORB/SIFT/SuperPoint): **10000**. Base = padrão da biblioteca; filtro de qualidade desligado. Métrica: inliers.

## AGRICOLA_MT

### ORB

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| orb.scaleFactor | 1.1 | 1241 | 1273 | 4475 |
| orb.scaleFactor | 1.2 | 984 | 1050 | 4114 |
| orb.scaleFactor | 1.3 | 912 | 960 | 3960 |
| orb.nlevels | 4 | 1006 | 1063 | 4272 |
| orb.nlevels | 8 | 984 | 1050 | 4114 |
| orb.nlevels | 12 | 951 | 1015 | 3820 |
| orb.edgeThreshold | 15 | 1349 | 1418 | 4487 |
| orb.edgeThreshold | 31 | 984 | 1050 | 4114 |
| orb.edgeThreshold | 51 | 652 | 703 | 3595 |
| nn_match_ratio | 0.7 | 930 | 955 | 4114 |
| nn_match_ratio | 0.8 | 984 | 1050 | 4114 |
| nn_match_ratio | 0.9 | 1039 | 1409 | 4114 |

**Adotado:** `orb.scaleFactor`=1.1, `orb.nlevels`=4, `orb.edgeThreshold`=15, `nn_match_ratio`=0.9
Faixa de inliers: 652–1349

### AKAZE

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| akaze.threshold | 0.0001 | 509 | 531 | 1699 |
| akaze.threshold | 0.0005 | 139 | 153 | 352 |
| akaze.threshold | 0.001 | 54 | 56 | 110 |
| akaze.threshold | 0.003 | 0 | 0 | 0 |
| akaze.nOctaves | 2 | 54 | 56 | 110 |
| akaze.nOctaves | 4 | 54 | 56 | 110 |
| akaze.nOctaves | 6 | 54 | 56 | 110 |
| akaze.nOctaveLayers | 2 | 39 | 41 | 72 |
| akaze.nOctaveLayers | 4 | 54 | 56 | 110 |
| akaze.nOctaveLayers | 6 | 56 | 57 | 111 |
| akaze.descriptor_channels | 1 | erro | | |
| akaze.descriptor_channels | 2 | erro | | |
| akaze.descriptor_channels | 3 | 54 | 56 | 110 |
| akaze.diffusivity | PM_G1 | 56 | 59 | 111 |
| akaze.diffusivity | PM_G2 | 54 | 56 | 110 |
| akaze.diffusivity | WEICKERT | 54 | 56 | 110 |
| akaze.diffusivity | CHARBONNIER | 52 | 53 | 98 |
| nn_match_ratio | 0.7 | 54 | 54 | 110 |
| nn_match_ratio | 0.8 | 54 | 56 | 110 |
| nn_match_ratio | 0.9 | 57 | 70 | 110 |

**Adotado:** `akaze.threshold`=0.0001, `akaze.nOctaves`=4, `akaze.nOctaveLayers`=6, `akaze.descriptor_channels`=3, `akaze.diffusivity`=PM_G1, `nn_match_ratio`=0.9
Faixa de inliers: 0–509

### SIFT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| sift.contrastThreshold | 0.01 | 3587 | 3612 | 6501 |
| sift.contrastThreshold | 0.02 | 876 | 897 | 2430 |
| sift.contrastThreshold | 0.04 | 484 | 501 | 1389 |
| sift.contrastThreshold | 0.06 | 177 | 187 | 391 |
| sift.edgeThreshold | 5 | 406 | 419 | 1226 |
| sift.edgeThreshold | 10 | 484 | 501 | 1389 |
| sift.edgeThreshold | 15 | 502 | 522 | 1423 |
| sift.edgeThreshold | 20 | 520 | 536 | 1449 |
| sift.sigma | 1.2 | 948 | 966 | 3242 |
| sift.sigma | 1.6 | 484 | 501 | 1389 |
| sift.sigma | 2.0 | 277 | 291 | 705 |
| sift.nOctaveLayers | 3 | 484 | 501 | 1389 |
| sift.nOctaveLayers | 4 | 588 | 601 | 1751 |
| sift.nOctaveLayers | 5 | 641 | 649 | 2015 |
| nn_match_ratio | 0.7 | 468 | 469 | 1389 |
| nn_match_ratio | 0.8 | 484 | 501 | 1389 |
| nn_match_ratio | 0.9 | 487 | 591 | 1389 |

**Adotado:** `sift.contrastThreshold`=0.01, `sift.edgeThreshold`=20, `sift.sigma`=1.2, `sift.nOctaveLayers`=5, `nn_match_ratio`=0.8
Faixa de inliers: 177–3587

### SUPERPOINT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| superpoint.detection_threshold | 0.0005 | 274 | 282 | 488 |
| superpoint.detection_threshold | 0.005 | 65 | 66 | 140 |
| superpoint.detection_threshold | 0.015 | 32 | 34 | 72 |
| superpoint.nms_radius | 2 | 389 | 421 | 762 |
| superpoint.nms_radius | 4 | 274 | 282 | 488 |
| superpoint.nms_radius | 8 | 216 | 223 | 367 |

**Adotado:** `superpoint.detection_threshold`=0.0005, `superpoint.nms_radius`=2
Faixa de inliers: 32–389

### LOFTR

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| loftr.pretrained | outdoor | 4484 | 4484 | 4484 |
| loftr.pretrained | indoor | 2910 | 3095 | 3095 |

**Adotado:** `loftr.pretrained`=outdoor
Faixa de inliers: 2910–4484

### MATCHFORMER

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| matchformer.match_coarse.thr | 0.05 | 4817 | 4985 | 4985 |
| matchformer.match_coarse.thr | 0.1 | 4964 | 4971 | 4971 |
| matchformer.match_coarse.thr | 0.15 | 4925 | 4963 | 4963 |
| matchformer.match_coarse.thr | 0.2 | 4951 | 4954 | 4954 |
| matchformer.match_coarse.thr | 0.25 | 4944 | 4944 | 4944 |
| matchformer.match_coarse.thr | 0.3 | 4937 | 4937 | 4937 |
| matchformer.match_coarse.thr | 0.35 | 4931 | 4931 | 4931 |

**Adotado:** `matchformer.match_coarse.thr`=0.2
Faixa de inliers: 4817–4964
