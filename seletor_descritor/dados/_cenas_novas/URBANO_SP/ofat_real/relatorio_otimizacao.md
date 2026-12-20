# OFAT v2 — relatório

Par: 2 primeiros quadros de cada rota quadrada, Mach 1.0. Orçamento comum de pontos (ORB/SIFT/SuperPoint): **10000**. Base = padrão da biblioteca; filtro de qualidade desligado. Métrica: inliers.

## URBANO_SP

### ORB

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| orb.scaleFactor | 1.1 | 4983 | 5137 | 10000 |
| orb.scaleFactor | 1.2 | 4560 | 4905 | 9867 |
| orb.scaleFactor | 1.3 | 4116 | 4427 | 9099 |
| orb.nlevels | 4 | 4680 | 4980 | 10000 |
| orb.nlevels | 8 | 4560 | 4905 | 9867 |
| orb.nlevels | 12 | 4099 | 4461 | 9011 |
| orb.edgeThreshold | 15 | 4739 | 5108 | 10000 |
| orb.edgeThreshold | 31 | 4560 | 4905 | 9867 |
| orb.edgeThreshold | 51 | 4025 | 4370 | 9319 |
| nn_match_ratio | 0.7 | 4271 | 4518 | 9867 |
| nn_match_ratio | 0.8 | 4560 | 4905 | 9867 |
| nn_match_ratio | 0.9 | 4747 | 5673 | 9867 |

**Adotado:** `orb.scaleFactor`=1.1, `orb.nlevels`=4, `orb.edgeThreshold`=15, `nn_match_ratio`=0.9
Faixa de inliers: 4025–4983

### AKAZE

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| akaze.threshold | 0.0001 | 4943 | 4979 | 7796 |
| akaze.threshold | 0.0005 | 3446 | 3469 | 5459 |
| akaze.threshold | 0.001 | 2366 | 2386 | 3784 |
| akaze.threshold | 0.003 | 557 | 568 | 895 |
| akaze.nOctaves | 2 | 2366 | 2386 | 3783 |
| akaze.nOctaves | 4 | 2366 | 2386 | 3784 |
| akaze.nOctaves | 6 | 2366 | 2386 | 3784 |
| akaze.nOctaveLayers | 2 | 2023 | 2042 | 3308 |
| akaze.nOctaveLayers | 4 | 2366 | 2386 | 3784 |
| akaze.nOctaveLayers | 6 | 2432 | 2454 | 3878 |
| akaze.descriptor_channels | 1 | erro | | |
| akaze.descriptor_channels | 2 | erro | | |
| akaze.descriptor_channels | 3 | 2366 | 2386 | 3784 |
| akaze.diffusivity | PM_G1 | 2389 | 2412 | 3840 |
| akaze.diffusivity | PM_G2 | 2366 | 2386 | 3784 |
| akaze.diffusivity | WEICKERT | 2309 | 2333 | 3709 |
| akaze.diffusivity | CHARBONNIER | 2301 | 2324 | 3705 |
| nn_match_ratio | 0.7 | 2310 | 2315 | 3784 |
| nn_match_ratio | 0.8 | 2366 | 2386 | 3784 |
| nn_match_ratio | 0.9 | 2407 | 2592 | 3784 |

**Adotado:** `akaze.threshold`=0.0001, `akaze.nOctaves`=4, `akaze.nOctaveLayers`=6, `akaze.descriptor_channels`=3, `akaze.diffusivity`=PM_G2, `nn_match_ratio`=0.9
Faixa de inliers: 557–4943

### SIFT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| sift.contrastThreshold | 0.01 | 5755 | 5791 | 10000 |
| sift.contrastThreshold | 0.02 | 5755 | 5791 | 9990 |
| sift.contrastThreshold | 0.04 | 5539 | 5575 | 9418 |
| sift.contrastThreshold | 0.06 | 4937 | 4971 | 8307 |
| sift.edgeThreshold | 5 | 4834 | 4862 | 8381 |
| sift.edgeThreshold | 10 | 5539 | 5575 | 9418 |
| sift.edgeThreshold | 15 | 5682 | 5716 | 9630 |
| sift.edgeThreshold | 20 | 5724 | 5757 | 9690 |
| sift.sigma | 1.2 | 5376 | 5432 | 10000 |
| sift.sigma | 1.6 | 5539 | 5575 | 9418 |
| sift.sigma | 2.0 | 3562 | 3604 | 5894 |
| sift.nOctaveLayers | 3 | 5539 | 5575 | 9418 |
| sift.nOctaveLayers | 4 | 5718 | 5758 | 10000 |
| sift.nOctaveLayers | 5 | 5775 | 5816 | 10000 |
| nn_match_ratio | 0.7 | 5497 | 5507 | 9418 |
| nn_match_ratio | 0.8 | 5539 | 5575 | 9418 |
| nn_match_ratio | 0.9 | 5584 | 5906 | 9418 |

**Adotado:** `sift.contrastThreshold`=0.01, `sift.edgeThreshold`=20, `sift.sigma`=1.6, `sift.nOctaveLayers`=5, `nn_match_ratio`=0.8
Faixa de inliers: 3562–5775

### SUPERPOINT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| superpoint.detection_threshold | 0.0005 | 1426 | 1602 | 2325 |
| superpoint.detection_threshold | 0.005 | 869 | 871 | 1266 |
| superpoint.detection_threshold | 0.015 | 630 | 634 | 915 |
| superpoint.nms_radius | 2 | 2615 | 2657 | 4230 |
| superpoint.nms_radius | 4 | 1426 | 1602 | 2325 |
| superpoint.nms_radius | 8 | 1336 | 1355 | 1908 |

**Adotado:** `superpoint.detection_threshold`=0.0005, `superpoint.nms_radius`=2
Faixa de inliers: 630–2615

### LOFTR

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| loftr.pretrained | outdoor | 4429 | 4429 | 4429 |
| loftr.pretrained | indoor | 3388 | 3461 | 3461 |

**Adotado:** `loftr.pretrained`=outdoor
Faixa de inliers: 3388–4429

### MATCHFORMER

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| matchformer.match_coarse.thr | 0.05 | 4922 | 4929 | 4929 |
| matchformer.match_coarse.thr | 0.1 | 4907 | 4914 | 4914 |
| matchformer.match_coarse.thr | 0.15 | 4906 | 4910 | 4910 |
| matchformer.match_coarse.thr | 0.2 | 4862 | 4903 | 4903 |
| matchformer.match_coarse.thr | 0.25 | 4887 | 4887 | 4887 |
| matchformer.match_coarse.thr | 0.3 | 4848 | 4849 | 4849 |
| matchformer.match_coarse.thr | 0.35 | 4789 | 4791 | 4791 |

**Adotado:** `matchformer.match_coarse.thr`=0.05
Faixa de inliers: 4789–4922
