"""Validacao nas 3 cenas novas (18 sequencias). Criterios fixados antes dos resultados (2026-12-19):
 A) o classificador treinado nas 56 sequencias da dissertacao preve falha nas cenas novas? AUC por grupo;
 B) os hibridos SP/SIFT e AKAZE/SIFT (e a regra de um limiar) ajustados nas 56 valem nas novas, contra o SIFT?
 C) com 5 cenas (treina em 4, testa na quinta), a textura passa a prever falha, e o hibrido melhora?
Vale mencionar se: textura >= 0,65 de AUC; ou hibrido com erro significativamente menor que o SIFT;
ou hibrido com erro sem diferenca significativa e >= 15 % menos tempo."""
import os, sys, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dados as D, caracteristicas as K
warnings.filterwarnings("ignore")
B = os.path.join(D.DADOS, "_cenas_novas"); CENAS = ["AGRICOLA_MT", "URBANO_SP", "CAATINGA_PE"]; NS = [1, 2, 3, 4, 6, 8]
NOVAS = [dict(fonte="NOVA", rota=c, sub=f"N{n}", base=os.path.join(B, c, f"sub{n}"), gt=os.path.join(B, c, f"sub{n}", "gt.csv"),
              res=os.path.join(B, c, f"sub{n}", "results"), id=f"NOVA/{c}/N{n}") for c in CENAS for n in NS]
if "--real" in sys.argv:      # gravacoes reais (campanha_real.py), mesma composicao das 56 da tese: Machs, extrapolacao, altitude
    ALT = {"AGRICOLA_MT": 1810, "URBANO_SP": 2170, "CAATINGA_PE": 1810}
    NOVAS = [dict(fonte="REAL", rota=c, sub=s, base=b, gt=os.path.join(b, "gt.csv"), res=os.path.join(b, "results"), id=f"REAL/{c}/{s}") for c in CENAS
             for s in [f"M{m}" for m in (0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0)] + [f"N{n}" for n in range(5, 11)] + [f"H{ALT[c] + h}N{n}" for h in (-500, 0, 750, 1500) for n in (1, 2, 3, 4)]
             for b in [os.path.join(B, c, "real", s)]]
_c = D.celulas; D.celulas = lambda: _c() + NOVAS
PC = os.path.join(D.DADOS, "carac_celulas")

OFAT = "--ofat" in sys.argv; SUF = "_ofat" if OFAT else "_real" if "--real" in sys.argv else ""

def csv_de(c, tag):
    """--ofat: usa os parametros otimizados na propria rota (campanha_cenas_novas.py); igual ao URBANO -> results/."""
    f = D._csv_resultado(os.path.join(os.path.dirname(c["res"]), "results_ofat_par1", tag)) if OFAT else None
    return f or D._csv_resultado(os.path.join(c["res"], tag))

def carregar(c):
    """Como D.carregar_celula, mas repoe os pares que o pipeline pulou (menos de 8 correspondencias ou RANSAC
    sem solucao). O pipeline nao gira nem avanca nesses pares: YAW_EST = DIST_EST = 0, zero inliers."""
    la, lo, pr = D.ler_gt(c); n = len(la) - 1; _, _, dist = D.GEOD.inv(lo[:-1], la[:-1], lo[1:], la[1:])
    yr = (np.diff(pr) + 180) % 360 - 180; out = []
    for tag in D.POOL:
        x = pd.read_csv(csv_de(c, tag)).set_index("IMG"); pul = np.setdiff1d(np.arange(n), x.index)
        assert len(x) + len(pul) == n and np.abs(x.YAW_REAL.values - yr[x.index]).max() < 0.05, (c["id"], tag)
        t = x["TEMPO(s)"].median() if len(x) else 0.5; x = x.reindex(range(n))
        for col, v in (("YAW_EST", 0.), ("DIST_EST", 0.), ("INLIERS", 0), ("MATCHES", 0), ("TEMPO(s)", t)): x[col] = x[col].fillna(v)
        x["YAW_REAL"] = x.YAW_REAL.fillna(pd.Series(yr)); x["DIST_REAL"] = x.DIST_REAL.fillna(pd.Series(dist)); x["DESC"] = tag; x["CELULA"] = c["id"]
        if len(pul): print(f"pares pulados: {c['id']} {D.CURTO[tag]} {len(pul)}/{n}")
        out.append(x.rename_axis("IMG").reset_index())
    return pd.concat(out, ignore_index=True)

if __name__ == "__main__":
    os.makedirs(PC, exist_ok=True)
    with ProcessPoolExecutor(6) as ex: list(ex.map(K._uma, NOVAS, [PC] * len(NOVAS)))
    if "--carac" in sys.argv: sys.exit()
    import avaliar_v2 as A, politicas as PO, politicas_v4 as P4, seletor as S
    GR = K.GRUPOS; SP, AK, SI = "SUPERPOINT_GPU", "AKAZE", "SIFT"
    P = []
    for c in NOVAS:
        d = carregar(c); d["fonte"], d["rota"], d["sub"] = c["fonte"], c["rota"], c["sub"]; P.append(d)
    Wn = S.tabela_larga(pd.concat(P), pd.concat([pd.read_csv(os.path.join(PC, c["id"].replace("/", "__") + ".csv")) for c in NOVAS]))
    Wn["ROTA"] = Wn.CELULA.str.split("/").str[1]; Wv = A.carregar(); W = pd.concat([Wv, Wn], ignore_index=True)
    ROT = W.ROTA.values; nova = np.isin(ROT, CENAS); F = PO.falhas(W); cur = [D.CURTO[d] for d in D.POOL]
    print("pares:", pd.Series(ROT).value_counts().to_dict())
    # checagem do replay com um descritor fixo
    for d in (SI, AK):
        for c, e, *_ in PO.avaliar(Wn, PO.Fixo(d)):
            x = pd.read_csv(csv_de(next(k for k in NOVAS if k["id"] == c), d))
            if len(x) < (Wn.CELULA == c).sum(): continue   # ultimo par pulado: o CSV nao traz o erro final
            g = 100 * x["ERRO_ACUM(m)"].iloc[-1] / x.DIST_REAL.sum()
            if abs(g - e) > 0.05: print("REPLAY DIVERGE", c, d, g, e)
    E = pd.DataFrame([dict(desc=D.CURTO[d], cel=c, e=e) for d in D.POOL for c, e, *_ in PO.avaliar(Wn, PO.Fixo(d))]); E["cena"] = E.cel.str.split("/").str[1]; E["N"] = E.cel.str.split("/").str[2]
    print("\nerro relativo % por sequencia"); print(E.pivot_table(index=["cena", "N"], columns="desc", values="e")[cur].round(2).to_string())
    fx = pd.cut(W.voo_sobrep, [-1, .2, .3, .5, .7, 1]); t = pd.DataFrame(F * 100., columns=cur)
    print("\nfalha % por cena"); print(t.groupby(ROT).mean().round(1).to_string())
    print("\nfalha % por sobreposicao, cenas novas"); u = t[nova].groupby(fx[nova]).mean().round(1); u["n"] = fx[nova].value_counts(); print(u.to_string())
    FAM = {"textura": ["IMG"], "correlacao": ["PAR"], "plano": ["VOO"], "inliers": ["INL"], "corr+plano+inl": ["PAR", "VOO", "INL"], "tudo": ["IMG", "PAR", "VOO", "INL"]}
    def X(f, d): return np.column_stack([PO.feats_posteriori(W, d) if g == "INL" else W[GR[g]].values for g in f])
    r = []
    for j, d in enumerate(D.POOL):
        for n, f in FAM.items():
            XX = X(f, d); m = PO._fit_clf("lgbm", XX[~nova], F[~nova, j])
            for c in CENAS + ["FLORESTA", "URBANO"]:
                te = ROT == c; a = roc_auc_score(F[te, j], PO._proba(m, XX[te])) if c in CENAS and F[te, j].any() else np.nan
                m5 = PO._fit_clf("lgbm", XX[~te], F[~te, j]); b = roc_auc_score(F[te, j], PO._proba(m5, XX[te])) if F[te, j].any() else np.nan
                r.append(dict(desc=D.CURTO[d], fam=n, cena=c, A=a, C=b))
    r = pd.DataFrame(r); r.to_csv(os.path.join(D.DADOS, f"novas_auc{SUF}.csv"), index=False)
    for k, n in (("A", "treino nas 56, teste nas novas (media das 3 cenas)"), ("C", "5 cenas, deixa uma fora (media)")):
        print("\nAUC", n); print(r.pivot_table(index="fam", columns="desc", values=k).loc[list(FAM), cur].round(2).to_string())
    print("\nAUC textura por cena (A)"); print(r[r.fam == "textura"].pivot_table(index="cena", columns="desc", values="A")[cur].round(2).to_string())
    orig = PO._clf; L = []
    def bloco(tag, tr, te):
        tr, te = tr.reset_index(drop=True), te.reset_index(drop=True); ref = np.mean([x[1] for x in PO.avaliar(tr, PO.Fixo(SI))])
        for n, p in [("SIFT", PO.Fixo(SI)), ("SP", PO.Fixo(SP)), ("AKAZE", PO.Fixo(AK)), ("IDEAL6", PO.Oraculo(D.POOL))]: L.extend(dict(t=tag, pol=n, op="", c=c, e=e, cu=cu, f=np.nan) for c, e, cu, _ in PO.avaliar(te, p))
        for s in range(5):
            PO._clf = lambda t, seed=0, s=s: orig(t, s)
            for a in (SP, AK):
                for pol in [P4.HibridoAlvo("lgbm", a, SI)] + ([PO.Cascata(a, SI)] if s == 0 else []):
                    pol.fit(tr); ops, _ = PO.ajustar(tr, pol, ref)
                    for op, p in ops.items(): L.extend(dict(t=tag, pol=pol.nome, op=op, c=c, e=e, cu=cu, f=fr[D.POOL.index(SI)]) for c, e, cu, fr in PO.avaliar(te, pol, p))
    bloco("B", Wv, Wn)
    for c in CENAS + ["FLORESTA", "URBANO"]: bloco("C", W[ROT != c], W[ROT == c])
    L = pd.DataFrame(L); L.to_csv(os.path.join(D.DADOS, f"novas_hibrido{SUF}.csv"), index=False)
    for tag, G in L.groupby("t"):
        s = G[G.pol == "SIFT"].set_index("c").e; print("\n==", tag, {"B": "ajuste nas 56, teste nas 18 novas", "C": "5 cenas, deixa uma fora (74 seq.)"}[tag])
        for (p, o), g in G.groupby(["pol", "op"], sort=False):
            q = g.groupby("c")[["e", "cu", "f"]].mean(); d = (q.e - s.loc[q.index]); pv = wilcoxon(d).pvalue if (d.abs() > 1e-9).any() else 1
            print(f"{p:22s}{o:10s} media {q.e.mean():.3f} mediana {q.e.median():.3f} pior {q.e.max():6.2f} tempo {q.cu.mean():.3f} SIFT {100*q.f.mean():5.1f}%  dif {d.mean():+.3f} p={pv:.3f}  " + " ".join(f"{c[:4]} {v:.2f}" for c, v in q.e.groupby(q.index.str.split('/').str[1]).mean().items()))
