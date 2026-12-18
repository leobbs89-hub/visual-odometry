"""Figuras do relatorio do seletor (figuras/*.png)."""
import os
import sys
import warnings

import cv2 as cv
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import avaliar_rotas_novas as N  # noqa: E402
import avaliar_v2 as A  # noqa: E402
import dados as D  # noqa: E402
import politicas as PO  # noqa: E402
import seletor as S  # noqa: E402

warnings.filterwarnings("ignore")
FIG = D.FIGS
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
COR = {"ORB": "#999999", "AKAZE": "#E69F00", "SIFT": "#0072B2", "SP": "#009E73",
       "LoFTR": "#CC79A7", "MF": "#D55E00"}
SEL = "#000000"


def nome(L):
    return L.politica + np.where(L.op.fillna("") != "", "[" + L.op.fillna("") + "]", "")


# --------------------------------------------------------------- 1. Pareto LORO
def fig_pareto():
    L = pd.read_csv(os.path.join(D.DADOS, "v2_loro_celulas.csv"))
    L["nome"] = nome(L)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cen in zip(axs, ("GPU", "CPU")):
        t = L[L.cenario == cen].groupby("nome").agg(e=("erro", "median"), m=("erro", "mean"),
                                                     c=("custo", "mean"))
        for n, r in t.iterrows():
            if n.startswith("FIXO_"):
                d = n[5:]
                ax.scatter(r.c, r.e, s=60, color=COR[d], zorder=3)
                ax.annotate(d, (r.c, r.e), xytext=(4, 3), textcoords="offset points", fontsize=8)
            elif n == "VBS":
                ax.scatter(r.c, r.e, marker="*", s=140, color="gold", edgecolor="k", zorder=4)
                ax.annotate("oráculo (VBS)", (r.c, r.e), xytext=(4, -10), textcoords="offset points", fontsize=8)
            elif n == "FUSAO_MEDIANA":
                ax.scatter(r.c, r.e, marker="s", s=40, color="w", edgecolor="k", zorder=3)
                ax.annotate("fusão (mediana)", (r.c, r.e), xytext=(-20, 6), textcoords="offset points", fontsize=8)
            elif n.startswith("CASCATA"):
                ax.scatter(r.c, r.e, marker="v", s=40, color="#56B4E9", edgecolor="k", zorder=3)
            elif n.startswith("HIBRIDO_LGBM_LEVE") or n.startswith("HIBRIDO_LGBM_NENHUM"):
                ax.scatter(r.c, r.e, marker="D", s=45, color=SEL, zorder=4)
            elif n.startswith("HIBRIDO"):
                ax.scatter(r.c, r.e, marker="D", s=30, color="#666666", zorder=3, alpha=.6)
            elif n.startswith("SELETOR"):
                ax.scatter(r.c, r.e, marker="o", s=30, facecolor="none", edgecolor="#666666", zorder=3)
        ax.set_xlabel("custo médio por par (s)")
        ax.set_ylabel("erro relativo final — mediana das células (%)")
        ax.set_title(f"Cenário {cen} (treina numa rota, testa na outra)")
        ax.set_ylim(0.3, 1.25)
    h = [plt.Line2D([], [], marker=m, ls="", color=c, mec="k" if e else c, mfc=f, ms=7, label=l)
         for m, c, f, e, l in [("D", SEL, SEL, 0, "híbrido LGBM (proposto)"),
                               ("D", "#666666", "#666666", 0, "híbrido RF/MLP/completo"),
                               ("v", "#56B4E9", "#56B4E9", 1, "cascata por nº de inliers"),
                               ("o", "#666666", "none", 0, "seletor a priori (só imagem)")]]
    axs[1].legend(handles=h, loc="upper right", fontsize=8, frameon=False)
    fig.savefig(os.path.join(FIG, "f2_pareto_loro.png"))
    plt.close(fig)


# --------------------------------------------------------------- 2. AUC e correlacoes
def fig_caracteristicas():
    a = pd.read_csv(os.path.join(D.DADOS, "carac_auc.csv"))
    piv = a.pivot(index="desc", columns="familia", values="auc")
    piv = piv.loc[["ORB", "AKAZE", "SIFT", "SP", "LoFTR", "MF"],
                  ["IMG", "PAR", "VOO", "LEVE", "COMPLETO", "INLIERS", "LEVE+INLIERS"]]
    s = pd.read_csv(os.path.join(D.DADOS, "carac_spearman.csv")).set_index("caracteristica")
    imp = pd.read_csv(os.path.join(D.DADOS, "carac_importancia.csv")).groupby("caracteristica").queda_auc.mean()
    fig = plt.figure(figsize=(13, 5.4))
    ax1 = fig.add_axes([0.03, 0.16, 0.27, 0.74])
    im = ax1.imshow(piv.values, cmap="viridis", vmin=0.5, vmax=0.95)
    ax1.set_xticks(range(piv.shape[1]), ["textura\n(IMG)", "corr. fase\n(PAR)", "plano voo\n(VOO)",
                                          "PAR+VOO", "todas", "inliers", "PAR+VOO\n+inliers"],
                   fontsize=7, rotation=35, ha="right")
    ax1.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax1.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="w" if piv.values[i, j] < 0.75 else "k")
    ax1.set_title("AUC da previsão de falha por descritor\n(treina numa rota, testa na outra)")
    fig.colorbar(im, cax=fig.add_axes([0.305, 0.16, 0.008, 0.74]))
    ax2 = fig.add_axes([0.45, 0.16, 0.22, 0.74])
    ordem = s.abs().max(1).sort_values().index
    im2 = ax2.imshow(s.loc[ordem].values, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    ax2.set_yticks(range(len(ordem)), ordem, fontsize=7)
    ax2.set_xticks(range(s.shape[1]), s.columns, fontsize=7)
    ax2.set_title("Spearman: característica × log|erro de guinada|")
    fig.colorbar(im2, cax=fig.add_axes([0.675, 0.16, 0.008, 0.74]))
    ax3 = fig.add_axes([0.81, 0.16, 0.17, 0.74])
    top = imp.sort_values().tail(10)
    ax3.barh(range(len(top)), top.values, color="#0072B2")
    ax3.set_yticks(range(len(top)), top.index, fontsize=7)
    ax3.set_xlabel("queda média de AUC")
    ax3.set_title("Importância por permutação\n(modelo com todas, teste)")
    fig.savefig(os.path.join(FIG, "f3_caracteristicas.png"))
    plt.close(fig)


# --------------------------------------------------------------- 3. rotas novas
ROTULO = {"NOVA/CHAMPAIGN_GRANDE/M1.0": "CHAMPAIGN_GRANDE\n(agrícola, EUA)",
          "NOVA/VARSOB_URBANO/var": "VARSOB_URBANO\n(sobrep. 90→1 %)",
          "NOVA/VARSOB_FLORESTA/var": "VARSOB_FLORESTA\n(sobrep. 90→7 %)",
          "NOVA/VARSOB_CHAMPAIGN/var": "VARSOB_CHAMPAIGN\n(confirmação)"}


def fig_rotas_novas():
    L = pd.read_csv(os.path.join(D.DADOS, "rotas_novas_celulas.csv"))
    L["nome"] = nome(L)
    for cen, prop in (("GPU", "HIBRIDO_LGBM_LEVE_SP>SIFT[precisao]"),
                      ("CPU", "HIBRIDO_LGBM_LEVE_AKAZE>SIFT[precisao]")):
        g = L[(L.cenario == cen) & L.teste.isin(ROTULO)]
        fixos = [n for n in g.nome.unique() if n.startswith("FIXO_")]
        series = fixos + ["VBS", prop]
        fig, ax = plt.subplots(figsize=(10, 3.8))
        w = 0.8 / len(series)
        for k, s_ in enumerate(series):
            v = [g[(g.teste == t) & (g.nome == s_)].erro.values[0] for t in ROTULO]
            cor = COR.get(s_[5:], "gold" if s_ == "VBS" else SEL)
            lab = s_[5:] if s_.startswith("FIXO_") else ("oráculo" if s_ == "VBS" else "híbrido proposto")
            ax.bar(np.arange(len(ROTULO)) + (k - len(series) / 2 + .5) * w, v, w, color=cor, label=lab,
                   edgecolor="k" if s_ in ("VBS", prop) else "none")
        ax.set_yscale("log")
        ax.axhline(2, color="r", lw=.8, ls="--")
        ax.set_xticks(range(len(ROTULO)), ROTULO.values(), fontsize=8)
        ax.set_ylabel("erro relativo final (%) — log")
        ax.set_title(f"Rotas não usadas no treino — cenário {cen}")
        ax.legend(ncol=len(series), fontsize=7, frameon=False, loc="upper left")
        fig.savefig(os.path.join(FIG, f"f4_rotas_novas_{cen}.png"))
        plt.close(fig)


# --------------------------------------------------------------- 4. trajetoria + escolhas
def fig_trajetoria(cid="NOVA/VARSOB_CHAMPAIGN/var", treino=None, arq="f5_trajetoria_varsob_champaign.png"):
    Wt = A.carregar()
    Wn = N.montar()
    c = [x for x in N.NOVAS if x["id"] == cid][0]
    S._GT[cid] = D.ler_gt(c)
    tr = (Wt if treino is None else Wt[Wt.ROTA == treino]).reset_index(drop=True)
    te = Wn[Wn.CELULA == cid].reset_index(drop=True)
    sbs = "SIFT"
    pol = PO.Hibrido("lgbm", "SUPERPOINT_GPU", sbs, "LEVE").fit(tr)
    ops, _ = PO.ajustar(tr, pol, np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(sbs))]))
    P = pol.probas(te)
    k, roda = pol.escolher(te, ops["precisao"], P)
    lat, lon, proa = S._GT[cid]
    ii = np.arange(len(te))
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_axes([0.04, 0.08, 0.42, 0.85])
    x0, y0 = lon[0], lat[0]
    kx, ky = 111320 * np.cos(np.radians(lat[0])) / 1000, 110540 / 1000

    def xy(la, lo):
        return (lo - x0) * kx, (la - y0) * ky
    ax.plot(*xy(lat, lon), color="k", lw=2.2, label="real (GPS)")
    for d, rot in (("SIFT", "SIFT"), ("SUPERPOINT_GPU", "SP"), ("MATCHFORMER_GPU", "MF")):
        e, _, la, lo = D.replay(lat, lon, proa, te[f"YAW_EST|{d}"].values, te[f"DIST_EST|{d}"].values,
                                te.DIST_REAL.values)
        ax.plot(*xy(la, lo), color=COR[rot], lw=1.2,
                label=f"{rot} fixo ({100 * e / te.DIST_REAL.sum():.1f} %)")
    Y = te[[f"YAW_EST|{d}" for d in D.POOL]].values[ii, k]
    Dd = te[[f"DIST_EST|{d}" for d in D.POOL]].values[ii, k]
    e, _, la, lo = D.replay(lat, lon, proa, Y, Dd, te.DIST_REAL.values)
    ax.plot(*xy(la, lo), color=SEL, lw=1.6, ls="--",
            label=f"híbrido SP→SIFT ({100 * e / te.DIST_REAL.sum():.1f} %)")
    X, Yy = xy(la[1:], lo[1:])
    esc = k == D.POOL.index("SIFT")
    ax.scatter(np.array(X)[esc], np.array(Yy)[esc], s=12, color=COR["SIFT"], zorder=5, label="pares escalados p/ SIFT")
    ax.set_aspect("equal")
    ax.set_xlabel("leste (km)")
    ax.set_ylabel("norte (km)")
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.set_title(ROTULO.get(cid, cid).replace("\n", " "))
    ax2 = fig.add_axes([0.55, 0.56, 0.42, 0.36])
    ax2.plot(te.voo_sobrep * 100, color="k", lw=1, label="sobreposição a priori (%)")
    ax2.set_ylabel("sobreposição (%)")
    ax2b = ax2.twinx()
    ax2b.plot(P, color="#D55E00", lw=1, label="P(falha do SP)")
    ax2b.axhline(ops["precisao"], color="#D55E00", ls=":", lw=.8)
    ax2b.set_ylabel("P(falha SP)", color="#D55E00")
    ax2.set_title("Decisão do híbrido ao longo da rota")
    ax3 = fig.add_axes([0.55, 0.10, 0.42, 0.30], sharex=ax2)
    for d, rot in (("SUPERPOINT_GPU", "SP"), ("SIFT", "SIFT")):
        ax3.plot(np.minimum(te[f"AY|{d}"].values, 30), color=COR[rot], lw=1, label=f"|erro guinada| {rot}")
    ax3.fill_between(ii, 0, 30, where=esc, color=COR["SIFT"], alpha=.12, step="mid", label="escalou")
    ax3.set_ylim(0, 30)
    ax3.set_xlabel("par")
    ax3.set_ylabel("erro guinada (°, cortado em 30)")
    ax3.legend(fontsize=7, frameon=False, ncol=3)
    fig.savefig(os.path.join(FIG, arq))
    plt.close(fig)
    return float(100 * e / te.DIST_REAL.sum()), float(esc.mean())


# --------------------------------------------------------------- 5. exemplos de imagens
def fig_exemplos():
    C = pd.read_csv(os.path.join(D.DADOS, "caracteristicas_pares.csv"))
    exemplos = [("FLORESTA", os.path.join(D.ROTAS_DIR, "FLORESTA", "mach_1.0"), 30),
                ("URBANO", os.path.join(D.ROTAS_DIR, "URBANO", "mach_1.0"), 30),
                ("CHAMPAIGN (nova)", os.path.join(D.ROTAS_DIR, "CHAMPAIGN_GRANDE", "mach_1.0"), 10)]
    import caracteristicas as CA
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, (rot, base, i) in zip(axs, exemplos):
        p = D._pasta_imagens(base)
        f = sorted(os.listdir(p))[i]
        im = CA.ler_img(os.path.join(p, f))
        c = CA.caract_imagem(im)
        ax.imshow(cv.cvtColor(im, cv.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(rot)
        ax.text(0, 1.0, f"incl. espectral {c['esp_inclinacao']:.2f}\nGLCM corr {c['glcm_corr']:.2f}\n"
                        f"FAST/100² px {c['fast_dens']:.0f}\nsem textura {100 * c['frac_sem_textura']:.0f} %",
                transform=ax.transAxes, va="top", fontsize=7, color="w",
                bbox=dict(facecolor="k", alpha=.55, lw=0))
    fig.savefig(os.path.join(FIG, "f1_exemplos_cenas.png"))
    plt.close(fig)


# --------------------------------------------------------------- 6. oraculo x fixos (LORO)
def fig_oraculo():
    L = pd.read_csv(os.path.join(D.DADOS, "v2_loro_celulas.csv"))
    L = L[L.cenario == "GPU"]
    L["nome"] = nome(L)
    cols = ["FIXO_ORB", "FIXO_AKAZE", "FIXO_SIFT", "FIXO_SP", "FIXO_LoFTR", "FIXO_MF",
            "FUSAO_MEDIANA", "HIBRIDO_LGBM_LEVE_SP>SIFT[precisao]", "VBS"]
    piv = L[L.nome.isin(cols)].pivot(index="celula", columns="nome", values="erro")[cols]
    ordem = sorted(piv.index, key=lambda s: (s.split("/")[0] != "CAMPANHA", s))
    piv = piv.loc[ordem]
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(np.log10(piv.values), cmap="magma_r", vmin=-1.3, vmax=1.7, aspect="auto")
    ax.set_xticks(range(len(cols)), ["ORB", "AKAZE", "SIFT", "SP", "LoFTR", "MF", "fusão", "híbrido", "oráculo"],
                  rotation=0, fontsize=8)
    ax.set_yticks(range(len(piv)), [s.replace("CAMPANHA/", "C/").replace("SOBREP/", "S/").replace("ALTITUDE/", "A/")
                                    for s in piv.index], fontsize=6)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                    color="w" if v > 1.5 else "k")
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("log10(erro relativo %)")
    ax.set_title("Erro relativo final por célula (teste leave-one-route-out, GPU)")
    fig.savefig(os.path.join(FIG, "f6_celulas_loro.png"))
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        globals()[sys.argv[1]]()
        sys.exit()
    fig_exemplos()
    fig_pareto()
    fig_caracteristicas()
    fig_oraculo()
    fig_rotas_novas()
    print("traj VARSOB_CHAMPAIGN:", fig_trajetoria())
    print("traj CHAMPAIGN_GRANDE:", fig_trajetoria("NOVA/CHAMPAIGN_GRANDE/M1.0", None, "f5b_trajetoria_champaign_grande.png"))
    print("traj VARSOB_URBANO:", fig_trajetoria("NOVA/VARSOB_URBANO/var", "FLORESTA", "f5c_trajetoria_varsob_urbano.png"))
