"""Figuras da dissertacao: mapa de AUC (Cap. 4) e esquema de decisao (Cap. 3)."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon
DIR = sys.argv[1]; dados = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dados")
plt.rcParams.update({"font.family": "serif", "font.size": 11})
R = pd.read_csv(os.path.join(dados, "diss_auc.csv"))
linhas = [("textura", "Textura da imagem"), ("correlacao", "Correlação de fase"), ("plano", "Plano de voo\n(sobreposição e GSD)"),
          ("inliers", "Correspondências\ne $inliers$"), ("correlacao+plano+inliers", "Correlação, plano\ne $inliers$")]
cols = [("ORB", "ORB"), ("AKAZE", "AKAZE"), ("SIFT", "SIFT"), ("SP", "SuperPoint"), ("LoFTR", "LoFTR"), ("MF", "MatchFormer")]
P = R.pivot_table(index="familia", columns="desc", values="auc_entre").loc[[l[0] for l in linhas], [c[0] for c in cols]]
f, ax = plt.subplots(figsize=(8.8, 3.6)); im = ax.imshow(P.values, cmap="YlGnBu", vmin=.5, vmax=1, aspect="auto")
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        v = P.values[i, j]; ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", color="white" if v > .80 else "black")
ax.set_xticks(range(len(cols)), [c[1] for c in cols]); ax.set_yticks(range(len(linhas)), [l[1] for l in linhas]); ax.xaxis.tick_top(); ax.tick_params(length=0); ax.tick_params(axis="x", labelsize=10.5)
ax.set_xticks([x - .5 for x in range(1, 6)], minor=True); ax.set_yticks([y - .5 for y in range(1, 5)], minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = f.colorbar(im, ax=ax, pad=.02); cb.set_label("AUC"); cb.set_ticks([.5, .6, .7, .8, .9, 1.0], labels=["0,5", "0,6", "0,7", "0,8", "0,9", "1,0"]); cb.outline.set_visible(False)
f.tight_layout(); f.savefig(os.path.join(DIR, "Cap4/figuras/auc_caracteristicas.png"), dpi=300)

f, ax = plt.subplots(figsize=(8.2, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
def cx(x, y, w, h, t, c="#eaf1f8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="#33475b", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5)
def seta(a, b, t=None, tx=None):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#33475b", lw=1.1, shrinkA=0, shrinkB=0))
    if t: ax.text(*tx, t, fontsize=9.5, ha="center", va="center")
cx(0, 16, 15, 12, "Par de\nquadros"); cx(20, 16, 18, 12, "Descritor\nrápido"); cx(43, 16, 17, 12, "Classificador:\nprobabilidade\nde falha $p$")
ax.add_patch(Polygon([(65, 22), (73, 30), (81, 22), (73, 14)], fc="#fdf3df", ec="#33475b", lw=1)); ax.text(73, 22, r"$p > \alpha$?", ha="center", va="center", fontsize=9.5)
cx(87, 16, 13, 12, "Mantém a\nestimativa", "#e8f4ea"); cx(64, 0, 18, 8, "Refaz o par\ncom o SIFT", "#f8e9e7"); cx(38, 0, 21, 8, "Correlação de fase\ne plano de voo")
seta((15, 22), (20, 22)); seta((38, 22), (43, 22)); seta((60, 22), (65, 22)); seta((81, 22), (87, 22), "não", (84, 24.2)); seta((73, 14), (73, 8), "sim", (76, 11)); seta((50, 8), (50, 16))
f.savefig(os.path.join(DIR, "Cap3/figuras/esquema_hibrido.png"), dpi=300, bbox_inches="tight", pad_inches=.05)
