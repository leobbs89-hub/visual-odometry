"""
Caracteristicas baratas de imagem/par para o seletor de descritor.

Tres familias (todas calculadas ANTES de casar features, custo de poucos ms):
  IMG  - textura/conteudo de cada quadro (media nos dois quadros do par):
         intensidade, entropia, variancia do Laplaciano, gradiente, entropia de
         orientacao, coerencia do tensor de estrutura, densidade e espalhamento
         de cantos FAST, energia de alta frequencia e inclinacao espectral,
         GLCM (Haralick 1973), indice de verde ExG, fracao de area sem textura.
  PAR  - correlacao de fase entre os dois quadros reduzidos (pico, deslocamento
         -> sobreposicao estimada pela imagem), diferenca de brilho/contraste.
  VOO  - a priori do plano de voo: sobreposicao esperada (passo/cobertura) e GSD.

Uso: python caracteristicas.py  -> dados/caracteristicas_pares.csv
      (tambem importado por avaliar_*.py para rotas novas)
"""
from __future__ import annotations

import os
import sys
import time

import cv2 as cv
import numpy as np
import pandas as pd
from pyproj import Geod

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402

FX = 554.2563
LADO = 320           # resolucao de trabalho das caracteristicas de imagem
GEOD = Geod(ellps="WGS84")


def _glcm(g, niveis=32):
    q = (g.astype(np.int32) * niveis) // 256
    a, b = q[:, :-1].ravel(), q[:, 1:].ravel()
    m = np.zeros((niveis, niveis))
    np.add.at(m, (a, b), 1)
    m = m + m.T
    m /= m.sum()
    i, j = np.indices(m.shape)
    mi, mj = (i * m).sum(), (j * m).sum()
    si, sj = np.sqrt(((i - mi) ** 2 * m).sum()), np.sqrt(((j - mj) ** 2 * m).sum())
    return dict(glcm_contraste=float(((i - j) ** 2 * m).sum()),
                glcm_homog=float((m / (1 + np.abs(i - j))).sum()),
                glcm_energia=float((m ** 2).sum()),
                glcm_corr=float((((i - mi) * (j - mj) * m).sum()) / (si * sj + 1e-9)))


def _espectro(g):
    f = np.fft.fftshift(np.abs(np.fft.fft2(g - g.mean())) ** 2)
    h, w = f.shape
    y, x = np.indices(f.shape)
    r = np.hypot(y - h / 2, x - w / 2) / (min(h, w) / 2)
    tot = f[r <= 1].sum() + 1e-9
    hf = f[(r > 0.25) & (r <= 1)].sum() / tot
    bins = np.linspace(0.02, 1, 25)
    idx = np.digitize(r.ravel(), bins)
    soma = np.bincount(idx, weights=f.ravel(), minlength=len(bins) + 1)
    cnt = np.bincount(idx, minlength=len(bins) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = (soma / cnt)[1:len(bins)]
    c = (bins[:-1] + bins[1:]) / 2
    ok = np.isfinite(p) & (p > 0)
    incl = np.polyfit(np.log(c[ok]), np.log(p[ok]), 1)[0]
    return dict(esp_alta_freq=float(hf), esp_inclinacao=float(incl))


_FAST = cv.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)


def caract_imagem(bgr):
    g0 = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    g = cv.resize(g0, (LADO, LADO), interpolation=cv.INTER_AREA)
    gf = g.astype(np.float32)
    out = {}
    out["int_media"] = float(gf.mean())
    out["int_desvio"] = float(gf.std())
    h = np.bincount(g.ravel(), minlength=256) / g.size
    out["entropia"] = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
    out["lap_var"] = float(cv.Laplacian(gf, cv.CV_32F).var())
    gx, gy = cv.Sobel(gf, cv.CV_32F, 1, 0), cv.Sobel(gf, cv.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    out["grad_medio"] = float(mag.mean())
    ang = (np.arctan2(gy, gx) % np.pi)
    ho, _ = np.histogram(ang, bins=16, range=(0, np.pi), weights=mag)
    ho = ho / (ho.sum() + 1e-9)
    out["orient_entropia"] = float(-(ho[ho > 0] * np.log2(ho[ho > 0])).sum())
    jxx, jyy, jxy = (cv.GaussianBlur(a, (0, 0), 2) for a in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    coer = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-6)
    out["coerencia"] = float(np.average(coer, weights=tr + 1e-6))
    kps = _FAST.detect(g0, None)
    out["fast_dens"] = len(kps) / (g0.size / 1e4)          # cantos por 100x100 px
    if kps:
        pts = np.array([k.pt for k in kps])
        cel = (pts // (g0.shape[0] / 8)).astype(int)
        out["fast_cobertura"] = len({tuple(c) for c in cel}) / 64.0
    else:
        out["fast_cobertura"] = 0.0
    out.update(_espectro(gf))
    out.update(_glcm(g))
    b, gr, r = [c.astype(np.float32) for c in cv.split(cv.resize(bgr, (LADO, LADO)))]
    s = b + gr + r + 1e-6
    out["exg"] = float(((2 * gr - r - b) / s).mean())
    out["saturacao"] = float(cv.cvtColor(cv.resize(bgr, (LADO, LADO)), cv.COLOR_BGR2HSV)[..., 1].mean())
    dl = cv.blur(gf, (9, 9))
    dlv = np.sqrt(np.maximum(cv.blur(gf * gf, (9, 9)) - dl * dl, 0))
    out["frac_sem_textura"] = float((dlv < 4).mean())
    return out


def caract_par(bgr1, bgr2, gt_par=None):
    a = cv.resize(cv.cvtColor(bgr1, cv.COLOR_BGR2GRAY), (128, 128), interpolation=cv.INTER_AREA).astype(np.float32)
    b = cv.resize(cv.cvtColor(bgr2, cv.COLOR_BGR2GRAY), (128, 128), interpolation=cv.INTER_AREA).astype(np.float32)
    win = cv.createHanningWindow((128, 128), cv.CV_32F)
    (dx, dy), resp = cv.phaseCorrelate(a, b, win)
    desl = float(np.hypot(dx, dy)) / 128.0
    out = dict(fc_pico=float(resp), fc_desl=desl,
               fc_sobrep=float(max(0.0, (1 - abs(dx) / 128) * (1 - abs(dy) / 128))),
               dif_brilho=float(abs(a.mean() - b.mean())),
               razao_contraste=float(min(a.std(), b.std()) / (max(a.std(), b.std()) + 1e-6)))
    return out


def ler_img(p, tentativas=5):
    """cv.imread com novas tentativas (OneDrive devolve None de forma transitoria)."""
    for k in range(tentativas):
        try:
            im = cv.imdecode(np.fromfile(p, np.uint8), cv.IMREAD_COLOR)
            if im is not None:
                return im
        except OSError:
            pass
        time.sleep(2 * (k + 1))
    raise IOError(p)


def caract_celula(base, gt_csv, cache=None):
    """DataFrame com uma linha por par (IMG = i) de uma sequencia."""
    pasta = D._pasta_imagens(base)
    fs = sorted(f for f in os.listdir(pasta) if f.lower().endswith(".png"))
    g = pd.read_csv(gt_csv)
    if len(fs) != len(g):
        raise RuntimeError(f"{base}: {len(fs)} imagens != {len(g)} linhas GT")
    cache = {} if cache is None else cache
    imgs, fi = {}, []
    for f in fs:
        p = os.path.join(pasta, f)
        imgs[f] = ler_img(p)
        k = (os.path.getsize(p), f, imgs[f][::64, ::64].tobytes())
        if k not in cache:
            cache[k] = caract_imagem(imgs[f])
        fi.append(cache[k])
    lat, lon, alt = g.Lat.values, g.Long.values, g.Altura.values
    _, _, passo = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    cob = 2 * np.tan(np.deg2rad(30)) * alt[:-1]
    linhas = []
    for i in range(len(fs) - 1):
        r = {"IMG": i}
        for k in fi[i]:
            r[k] = 0.5 * (fi[i][k] + fi[i + 1][k])
        r.update(caract_par(imgs[fs[i]], imgs[fs[i + 1]]))
        r["voo_sobrep"] = float(1 - passo[i] / cob[i])
        r["voo_gsd"] = float(alt[i] / FX)
        linhas.append(r)
    return pd.DataFrame(linhas)


GRUPOS = {
    "IMG": ["int_media", "int_desvio", "entropia", "lap_var", "grad_medio", "orient_entropia",
            "coerencia", "fast_dens", "fast_cobertura", "esp_alta_freq", "esp_inclinacao",
            "glcm_contraste", "glcm_homog", "glcm_energia", "glcm_corr", "exg", "saturacao",
            "frac_sem_textura"],
    "PAR": ["fc_pico", "fc_desl", "fc_sobrep", "dif_brilho", "razao_contraste"],
    "VOO": ["voo_sobrep", "voo_gsd"],
}


def _uma(c, pasta_cel):
    out = os.path.join(pasta_cel, c["id"].replace("/", "__") + ".csv")
    if os.path.exists(out):
        return "cache"
    f = caract_celula(c["base"], c["gt"])
    f["CELULA"] = c["id"]
    f.to_csv(out, index=False)
    return len(f)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    cs = [c for c in D.celulas() if os.path.isdir(os.path.join(c["res"], "SIFT"))]
    pasta_cel = os.path.join(D.DADOS, "carac_celulas")
    os.makedirs(pasta_cel, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        futs = {ex.submit(_uma, c, pasta_cel): c["id"] for c in cs}
        for fu in futs:
            print(futs[fu], fu.result(), f"{time.time()-t0:.0f}s", flush=True)
    todos = [pd.read_csv(os.path.join(pasta_cel, c["id"].replace("/", "__") + ".csv")) for c in cs]
    pd.concat(todos).to_csv(os.path.join(D.DADOS, "caracteristicas_pares.csv"), index=False)
    # custo por quadro das caracteristicas
    img = ler_img(os.path.join(D._pasta_imagens(D.celulas()[0]["base"]),
                                 sorted(os.listdir(D._pasta_imagens(D.celulas()[0]["base"])))[0]))
    t = time.perf_counter()
    for _ in range(20):
        caract_imagem(img); caract_par(img, img)
    print(f"custo por quadro: {(time.perf_counter()-t)/20*1000:.1f} ms")
