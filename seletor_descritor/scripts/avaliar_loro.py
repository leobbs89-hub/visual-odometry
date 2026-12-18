"""
Experimento principal: validacao leave-one-route-out (treina numa cena, testa
na outra). Todas as politicas sao avaliadas pelo replay da trajetoria.

Hiperparametros de decisao (lambda do seletor, theta da cascata) sao escolhidos
SO no treino, com predicoes fora-da-dobra (GroupKFold por celula), pelo criterio:
  "precisao":  menor erro relativo medio nas celulas de treino;
  "economico": menor custo medio cujo erro medio de treino <= 1,05 x o do
               melhor descritor fixo de treino (SBS).
Saidas: dados/loro_celulas.csv, dados/loro_pareto.csv, dados/loro_predicoes.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import dados as D  # noqa: E402
import seletor as S  # noqa: E402

POOL = S.POOL
LAMS = np.r_[0, np.geomspace(0.02, 20, 30)]
CASCATAS = [("SUPERPOINT_GPU", "SIFT"), ("AKAZE", "SIFT"), ("SUPERPOINT_GPU", "LOFTR_GPU")]
MODELOS = ["lgbm", "rf", "mlp"]
CUSTO_CARAC = 0.02      # s/par (medido em caracteristicas.py; arredondado para cima)


def carregar():
    P = pd.read_csv(os.path.join(D.DADOS, "pares.csv"))
    C = pd.read_csv(os.path.join(D.DADOS, "caracteristicas_pares.csv"))
    W = S.tabela_larga(P, C)
    W["ROTA"] = W.CELULA.map(S.rota_de)
    return W


def oof(W, tipo, nfold=5):
    """Predicoes fora-da-dobra agrupadas por celula (sem vazamento entre pares vizinhos)."""
    cel = W.CELULA.unique()
    rng = np.random.default_rng(0)
    rng.shuffle(cel)
    grupos = {c: i % nfold for i, c in enumerate(cel)}
    g = W.CELULA.map(grupos).values
    pred = np.zeros((len(W), len(POOL)))
    for k in range(nfold):
        m = S.ModeloDesempenho(tipo).fit(W[g != k])
        pred[g == k] = m.predict(W[g == k])
    return pred


def avaliar_politica(W, escolha_fn, c):
    """escolha_fn(Wc, idx) -> (k, custo_par). Devolve [(celula, erro, custo)]."""
    out = []
    for cid, Wc in W.groupby("CELULA", sort=False):
        k, cp = escolha_fn(Wc, Wc.index)
        out.append((cid, S.erro_rel(Wc, k), float(np.mean(cp))))
    return out


def escolher_op(curva, ref_erro):
    """curva: lista (param, erro_medio, custo_medio). Devolve (precisao, economico)."""
    prec = min(curva, key=lambda t: t[1])
    ok = [t for t in curva if t[1] <= 1.05 * ref_erro]
    eco = min(ok, key=lambda t: t[2]) if ok else prec
    return prec[0], eco[0]


def main():
    W = carregar()
    print("pares:", len(W), "celulas:", W.CELULA.nunique())
    linhas, pareto, preds = [], [], []
    for teste in ("URBANO", "FLORESTA"):
        tr = W[W.ROTA != teste].reset_index(drop=True)
        te = W[W.ROTA == teste].reset_index(drop=True)
        c = S.custos(tr)
        cf = c + CUSTO_CARAC
        print(f"\n=== treino {set(tr.ROTA)} ({len(tr)} pares) -> teste {teste} ({len(te)} pares)")
        print("custos (s/par):", dict(zip([D.CURTO[d] for d in POOL], c.round(3))))

        def reg(nome, res, op=""):
            for cid, e, cu in res:
                linhas.append(dict(teste=teste, politica=nome, op=op, celula=cid, erro=e, custo=cu))

        # --- descritores fixos e SBS do treino
        erro_tr_fixo = {}
        for j, d in enumerate(POOL):
            r_tr = avaliar_politica(tr, lambda Wc, ix, j=j: (np.full(len(Wc), j), np.full(len(Wc), c[j])), c)
            erro_tr_fixo[d] = np.mean([e for _, e, _ in r_tr])
            reg(f"FIXO_{D.CURTO[d]}", avaliar_politica(
                te, lambda Wc, ix, j=j: (np.full(len(Wc), j), np.full(len(Wc), c[j])), c))
        sbs = min(erro_tr_fixo, key=erro_tr_fixo.get)
        ref = erro_tr_fixo[sbs]
        print("SBS do treino:", sbs, f"{ref:.3f}%")
        j = POOL.index(sbs)
        reg("SBS", avaliar_politica(te, lambda Wc, ix: (np.full(len(Wc), j), np.full(len(Wc), c[j])), c))

        # --- oraculo e fusao
        def oraculo(Wc, ix):
            k = np.argmin(Wc[[f"AY|{d}" for d in POOL]].values, 1)
            return k, c[k]
        reg("VBS", avaliar_politica(te, oraculo, c))
        res = [(cid, S.erro_rel_fusao(Wc), c.sum()) for cid, Wc in te.groupby("CELULA", sort=False)]
        reg("FUSAO_MEDIANA", res)

        # --- cascatas por confianca (theta no treino)
        for a, b in CASCATAS:
            ia = POOL.index(a)
            thetas = np.unique(np.quantile(tr[f"INLIERS|{a}"], np.linspace(0, 1, 41)))
            curva = []
            for th in thetas:
                def f(Wc, ix, th=th):
                    k, esc = S.escolher_cascata(Wc, a, b, th)
                    return k, c[ia] + esc * c[POOL.index(b)]
                r = avaliar_politica(tr, f, c)
                curva.append((th, np.mean([e for _, e, _ in r]), np.mean([cu for *_, cu in r])))
            for op, th in zip(("precisao", "economico"), escolher_op(curva, ref)):
                def f(Wc, ix, th=th):
                    k, esc = S.escolher_cascata(Wc, a, b, th)
                    return k, c[ia] + esc * c[POOL.index(b)]
                reg(f"CASCATA_{D.CURTO[a]}>{D.CURTO[b]}", avaliar_politica(te, f, c), op)
                print(f"  cascata {a}>{b} {op}: theta={th:.0f}")

        # --- seletores aprendidos
        for tipo in MODELOS:
            p_tr = oof(tr, tipo)
            curva = []
            for lam in LAMS:
                ptr = pd.DataFrame(p_tr, index=tr.index)

                def f(Wc, ix, lam=lam):
                    k = S.escolher_modelo(ptr.loc[ix].values, cf, lam)
                    return k, cf[k]
                r = avaliar_politica(tr, f, c)
                curva.append((lam, np.mean([e for _, e, _ in r]), np.mean([cu for *_, cu in r])))
            m = S.ModeloDesempenho(tipo).fit(tr)
            p_te = pd.DataFrame(m.predict(te), index=te.index)
            if tipo == "lgbm":
                pp = te[["CELULA", "IMG"]].copy()
                for jj, d in enumerate(POOL):
                    pp[f"pred|{d}"] = p_te[jj].values
                    pp[f"real|{d}"] = np.log10(te[f"AY|{d}"].values + S.EPS)
                pp["teste"] = teste
                preds.append(pp)
            for lam, etr, ctr in curva:      # fronteira de Pareto no teste
                def f(Wc, ix, lam=lam):
                    k = S.escolher_modelo(p_te.loc[ix].values, cf, lam)
                    return k, cf[k]
                r = avaliar_politica(te, f, c)
                pareto.append(dict(teste=teste, modelo=tipo, lam=lam, erro_treino=etr, custo_treino=ctr,
                                   erro_teste=np.mean([e for _, e, _ in r]),
                                   mediana_teste=np.median([e for _, e, _ in r]),
                                   custo_teste=np.mean([cu for *_, cu in r])))
            for op, lam in zip(("precisao", "economico"), escolher_op(curva, ref)):
                def f(Wc, ix, lam=lam):
                    k = S.escolher_modelo(p_te.loc[ix].values, cf, lam)
                    return k, cf[k]
                reg(f"SELETOR_{tipo.upper()}", avaliar_politica(te, f, c), op)
                print(f"  seletor {tipo} {op}: lambda={lam:.3f}")

    L = pd.DataFrame(linhas)
    L.to_csv(os.path.join(D.DADOS, "loro_celulas.csv"), index=False)
    pd.DataFrame(pareto).to_csv(os.path.join(D.DADOS, "loro_pareto.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(D.DADOS, "loro_predicoes.csv"), index=False)
    L["nome"] = L.politica + np.where(L.op != "", "[" + L.op + "]", "")
    t = L.groupby("nome").agg(media=("erro", "mean"), mediana=("erro", "median"), pior=("erro", "max"),
                              acima2=("erro", lambda e: int((e > 2).sum())), custo=("custo", "mean"))
    print("\n", t.sort_values("media").round(3).to_string())


if __name__ == "__main__":
    main()
