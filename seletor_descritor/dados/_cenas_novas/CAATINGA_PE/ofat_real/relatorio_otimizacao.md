# OFAT v2 — relatório

Par: 2 primeiros quadros de cada rota quadrada, Mach 1.0. Orçamento comum de pontos (ORB/SIFT/SuperPoint): **10000**. Base = padrão da biblioteca; filtro de qualidade desligado. Métrica: inliers.

## CAATINGA_PE

### ORB

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| orb.scaleFactor | 1.1 | 4719 | 4785 | 8795 |
| orb.scaleFactor | 1.2 | 3695 | 3860 | 7729 |
| orb.scaleFactor | 1.3 | 3493 | 3632 | 7258 |
| orb.nlevels | 4 | 4499 | 4670 | 9501 |
| orb.nlevels | 8 | 3695 | 3860 | 7729 |
| orb.nlevels | 12 | 3252 | 3390 | 6830 |
| orb.edgeThreshold | 15 | 3897 | 4086 | 8096 |
| orb.edgeThreshold | 31 | 3695 | 3860 | 7729 |
| orb.edgeThreshold | 51 | 3314 | 3455 | 7130 |
| nn_match_ratio | 0.7 | 3479 | 3589 | 7729 |
| nn_match_ratio | 0.8 | 3695 | 3860 | 7729 |
| nn_match_ratio | 0.9 | 3947 | 4458 | 7729 |

**Adotado:** `orb.scaleFactor`=1.1, `orb.nlevels`=4, `orb.edgeThreshold`=15, `nn_match_ratio`=0.9
Faixa de inliers: 3252–4719

### AKAZE

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| akaze.threshold | 0.0001 | 3718 | 3738 | 6064 |
| akaze.threshold | 0.0005 | 840 | 848 | 1327 |
| akaze.threshold | 0.001 | 185 | 185 | 279 |
| akaze.threshold | 0.003 | 0 | 0 | 0 |
| akaze.nOctaves | 2 | 185 | 185 | 279 |
| akaze.nOctaves | 4 | 185 | 185 | 279 |
| akaze.nOctaves | 6 | 185 | 185 | 279 |
| akaze.nOctaveLayers | 2 | 173 | 173 | 267 |
| akaze.nOctaveLayers | 4 | 185 | 185 | 279 |
| akaze.nOctaveLayers | 6 | 192 | 192 | 290 |
| akaze.descriptor_channels | 1 | erro | | |
| akaze.descriptor_channels | 2 | erro | | |
| akaze.descriptor_channels | 3 | 185 | 185 | 279 |
| akaze.diffusivity | PM_G1 | 189 | 189 | 285 |
| akaze.diffusivity | PM_G2 | 185 | 185 | 279 |
| akaze.diffusivity | WEICKERT | 181 | 181 | 277 |
| akaze.diffusivity | CHARBONNIER | 181 | 181 | 277 |
| nn_match_ratio | 0.7 | 178 | 178 | 279 |
| nn_match_ratio | 0.8 | 185 | 185 | 279 |
| nn_match_ratio | 0.9 | 188 | 201 | 279 |

**Adotado:** `akaze.threshold`=0.0001, `akaze.nOctaves`=4, `akaze.nOctaveLayers`=6, `akaze.descriptor_channels`=3, `akaze.diffusivity`=PM_G1, `nn_match_ratio`=0.9
Faixa de inliers: 0–3718

### SIFT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| sift.contrastThreshold | 0.01 | 3890 | 3893 | 7230 |
| sift.contrastThreshold | 0.02 | 3811 | 3813 | 7062 |
| sift.contrastThreshold | 0.04 | 2988 | 2989 | 5361 |
| sift.contrastThreshold | 0.06 | 1548 | 1551 | 2731 |
| sift.edgeThreshold | 5 | 2861 | 2864 | 5189 |
| sift.edgeThreshold | 10 | 2988 | 2989 | 5361 |
| sift.edgeThreshold | 15 | 2996 | 2998 | 5374 |
| sift.edgeThreshold | 20 | 2998 | 3000 | 5380 |
| sift.sigma | 1.2 | 4895 | 4903 | 10000 |
| sift.sigma | 1.6 | 2988 | 2989 | 5361 |
| sift.sigma | 2.0 | 1500 | 1503 | 2535 |
| sift.nOctaveLayers | 3 | 2988 | 2989 | 5361 |
| sift.nOctaveLayers | 4 | 3712 | 3713 | 6715 |
| sift.nOctaveLayers | 5 | 4133 | 4137 | 7587 |
| nn_match_ratio | 0.7 | 2955 | 2955 | 5361 |
| nn_match_ratio | 0.8 | 2988 | 2989 | 5361 |
| nn_match_ratio | 0.9 | 2996 | 3120 | 5361 |

**Adotado:** `sift.contrastThreshold`=0.01, `sift.edgeThreshold`=10, `sift.sigma`=1.2, `sift.nOctaveLayers`=5, `nn_match_ratio`=0.8
Faixa de inliers: 1500–4895

### SUPERPOINT

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| superpoint.detection_threshold | 0.0005 | 163 | 163 | 250 |
| superpoint.detection_threshold | 0.005 | 37 | 38 | 62 |
| superpoint.detection_threshold | 0.015 | 16 | 16 | 25 |
| superpoint.nms_radius | 2 | 216 | 218 | 360 |
| superpoint.nms_radius | 4 | 163 | 163 | 250 |
| superpoint.nms_radius | 8 | 148 | 152 | 228 |

**Adotado:** `superpoint.detection_threshold`=0.0005, `superpoint.nms_radius`=2
Faixa de inliers: 16–216

### LOFTR

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| loftr.pretrained | outdoor | 4484 | 4484 | 4484 |
| loftr.pretrained | indoor | 3096 | 3189 | 3189 |

**Adotado:** `loftr.pretrained`=outdoor
Faixa de inliers: 3096–4484

### MATCHFORMER

| Parâmetro | Valor | Inliers | Matches | Pontos |
|---|---|---|---|---|
| matchformer.match_coarse.thr | 0.05 | 5000 | 5016 | 5016 |
| matchformer.match_coarse.thr | 0.1 | 4975 | 4988 | 4988 |
| matchformer.match_coarse.thr | 0.15 | 4970 | 4973 | 4973 |
| matchformer.match_coarse.thr | 0.2 | 4966 | 4969 | 4969 |
| matchformer.match_coarse.thr | 0.25 | 4962 | 4965 | 4965 |
| matchformer.match_coarse.thr | 0.3 | 4963 | 4964 | 4964 |
| matchformer.match_coarse.thr | 0.35 | 4962 | 4963 | 4963 |

**Adotado:** `matchformer.match_coarse.thr`=0.2
Faixa de inliers: 4962–5000
