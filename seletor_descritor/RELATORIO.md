# Seletor automático de descritor por par de quadros: relatório

> **Atualização de 2026-12-19.** (1) Parte deste estudo entrou na dissertação (Cap. 3 e 4), sem
> ALIKED/DISK. (2) O teste pareado nas 56 sequências mostrou que o híbrido SuperPoint+SIFT **não** é
> significativamente melhor que o SIFT (0,583 % contra 0,622 %, p = 0,35); onde o texto abaixo diz que
> ele "melhora", leia-se "empata". O ganho do AKAZE+SIFT é de tempo (19 % menos, p = 0,18 no erro).
> (3) Validação em três cenas novas concluída em 2026-12-20: seção 3.7. (4) A worktree fica em `~/MESTRADO_REPOS/CODIGOS/`, fora do OneDrive.

Data: 2026-12-17. Branch `seletor-descritor` do repositório `visual-odometry`, worktree em
`CODIGOS/visual-odometry-seletor/`. Nada foi alterado no pipeline oficial, nos resultados da
campanha nem na dissertação.

## 1. Resposta curta

1. **A característica que decide o descritor é a sobreposição entre os quadros, não a textura.**
   Sem os inliers, as melhores fontes de informação são a sobreposição a priori do plano de voo
   e o pico da correlação de fase entre os quadros: com elas, a falha de cada descritor numa cena
   nunca vista tem AUC de 0,69 a 0,90. A textura (gradiente, GLCM, entropia, espectro, cantos
   FAST) fica em AUC 0,49–0,57, praticamente o acaso. Ela só explica a *magnitude* do erro do ORB
   e do SuperPoint dentro de uma mesma cena: imagens lisas, com pouca alta frequência, dão erro
   maior.
2. **Seletores só pela imagem ("a priori") não generalizam de uma cena para outra.** Treinados
   na FLORESTA e aplicados ao URBANO (e vice-versa), escolhem descritores baratos e colapsam
   (até 42–61%). Na rota agrícola nova, chegaram a escolher o LoFTR justamente nas curvas em que
   ele explode.
3. **A política que funciona é um híbrido introspectivo.** Ela roda um descritor barato
   (SuperPoint na GPU, AKAZE na CPU), e um classificador LightGBM prevê a falha dele a partir
   dos inliers + correlação de fase + sobreposição a priori. Se o risco passa de um limiar, o par
   é refeito com o SIFT.
   - Nos dados da dissertação (treina numa rota, testa na outra), iguala ou melhora levemente o
     SIFT pelo mesmo custo na GPU: média 0,654% contra 0,671%, mediana 0,479% contra 0,502%.
     Fecha de 10 a 20% do gap até o oráculo.
   - Na CPU, o ganho é de custo: 56% do custo do SIFT, com 16% a mais de erro médio.
   - Na rota de confirmação nunca vista (VARSOB_CHAMPAIGN), iguala o SIFT (2,59–2,62%) custando
     17 a 26% menos. Os outros cinco descritores colapsam ali (30 a 87%).
4. **Limite:** o híbrido herda as falhas do descritor para o qual escala. Na VARSOB_URBANO, com
   pares de 1 a 7% de sobreposição, o SIFT erra 113° num par e o híbrido herda os 59%.
5. **O espaço para qualquer seletor é pequeno nesta campanha.** O SIFT com 10 mil pontos já fica
   a 0,17 p.p. do oráculo por par. É o mesmo padrão de Holtz et al. (2016), o precedente mais
   próximo: ganho de poucos % sobre o melhor algoritmo isolado e grande sobre o pior.

**Recomendação para a dissertação:** o resultado é **modesto**, e como contribuição central não
justifica um capítulo. O que vale mostrar é: (a) a resposta à pergunta "o que define o descritor"
(é a sobreposição, não a textura, Fig. 3), que conversa diretamente com os estudos de sobreposição
e guinada já existentes; e (b) o híbrido como prova de conceito de custo (mesma precisão do SIFT
com até ~25% menos tempo na rota nova), numa seção curta da Discussão ou em Trabalhos Futuros.
Não integrei nada no texto: a decisão é sua.

## 2. Método

### 2.1 Replay offline (sem rodar o pipeline de novo)
O pipeline é markoviano por par: `proa ← proa + YAW_EST`, `posição ← geod.fwd(posição, proa,
DIST_EST)`, com proa inicial real e semente de GPS no par 0. Assim, qualquer política que escolha
o descritor par a par pode ser avaliada recombinando os CSVs por par já gravados. O replay
reproduz o `ERRO_ACUM` gravado com diferença mediana de 0,0009% da distância (pior caso 0,04%)
nas 240 execuções conferidas (`dados/validacao_replay.csv`). A única exceção é um run já
divergente (AKAZE SOBREP/FLORESTA/N9, 59 km de erro), em que a dinâmica é caótica.

### 2.2 Dados
- **Treino/validação:** 40 sequências × 6 descritores (ORB, AKAZE, SIFT, SuperPoint GPU, LoFTR GPU,
  MatchFormer GPU), 5124 pares, sempre com a configuração OFAT v2 e o filtro desligado. São a
  campanha (14), o estudo de sobreposição N = 5–9 (10) e o estudo de altitude da FLORESTA (16).
  N = 10 ficou de fora porque não tem os 6 descritores.
- **Rotas novas, nunca usadas para escolher nada** (18 + 24 execuções novas na GPU, 21,5 min):
  - CHAMPAIGN_GRANDE: cena agrícola, Illinois, 114 quadros;
  - VARSOB_URBANO e VARSOB_FLORESTA: "sobreposição variável", quadros do Mach 0.5 com passo de
    1 a 9, emulando variação de velocidade e perda de quadros, com sobreposição de 90 a 1–7%;
  - VARSOB_CHAMPAIGN: confirmação final, rodada depois que as políticas já estavam fixadas.
  - As CHAMPAIGN pequenas (24 quadros) ficaram só como estresse: geometria antiga, 77–85° por
    quadro, e todos colapsam.

### 2.3 Características (todas antes de casar features)
| família | características | custo |
|---|---|---|
| IMG (textura) | intensidade, entropia, var. do Laplaciano, gradiente, entropia de orientação, coerência do tensor de estrutura, densidade/cobertura FAST, energia de alta frequência e inclinação espectral, GLCM (contraste, homogeneidade, energia, correlação), ExG, saturação, fração sem textura | 61 ms/par |
| PAR | correlação de fase 128×128 (pico, deslocamento, sobreposição estimada), diferença de brilho, razão de contraste | 2 ms |
| VOO | sobreposição a priori = 1 − passo/pegada (velocidade × intervalo, AGL), GSD | ~0 |
| a posteriori | inliers, matches e razão de inliers do descritor barato (só no híbrido) | já pagos |

### 2.4 Formulação (seleção de algoritmos por instância)
- Referências da literatura de seleção de algoritmos (Rice 1976; Lindauer et al. 2019): **SBS**
  é o melhor descritor fixo no treino (sempre o SIFT); **VBS** é o oráculo por par; a métrica é a
  fração do gap fechado `1 − (m − m_VBS)/(m_SBS − m_VBS)`.
- Rótulo de falha: `|erro_guinada_d| − min_d' |erro_guinada_d'| > 0,2°`. O erro relativo ao
  melhor do par remove o erro comum do ground truth (há curvas em que *todos* erram 2–8° igual).
- Avaliação: erro relativo final da trajetória pelo replay e custo por par = tempo medido de cada
  descritor rodado, + 50% quando troca de descritor (é preciso detectar de novo no quadro
  anterior), + custo das características.
- Validação **leave-one-route-out** (treina na FLORESTA, testa no URBANO e vice-versa). Os
  limiares de decisão são escolhidos só no treino, com predições fora-da-dobra agrupadas por
  sequência (Roberts et al. 2017). Há dois pontos de operação: "precisão" (menor erro médio no
  treino) e "econômico" (menor custo com erro ≤ 1,05 × SBS).
- Modelos: LightGBM, random forest e uma rede neural MLP (64-32). A MLP entrou como comparação: a
  literatura (Grinsztajn et al. 2022) prevê, e os resultados confirmam, que árvores vencem em
  tabelas de ~5 mil amostras.

## 3. Resultados

### 3.1 Cenas e características
![exemplos](figuras/f1_exemplos_cenas.png)

![caracteristicas](figuras/f3_caracteristicas.png)

*Fig. 3: à esquerda, a AUC da previsão de falha em cena nunca vista, por família de
características. A textura sozinha não prevê nada (0,49–0,57). A sobreposição a priori e a
correlação de fase sim. Para o SuperPoint, inliers + PAR + VOO vão a 0,87 (os dois tipos de sinal
se completam). No centro, ORB e SP correlacionam com a textura (inclinação espectral, GLCM corr,
coerência), e AKAZE/SIFT/LoFTR/MF correlacionam com a sobreposição. À direita, `voo_sobrep`
domina a importância por permutação.*

Árvore de decisão rasa (interpretável) da falha do SuperPoint (`dados/arvore_SP.txt`): ela separa
primeiro pela razão de inliers do SP (≤ 0,94) e depois pela sobreposição a priori (≤ 37–50%). Em
português: **"se o SP casou com razão de inliers alta e a sobreposição prevista passa de ~40%,
confie no SP; senão, escale"**.

### 3.2 Treina numa rota, testa na outra (40 sequências)
![pareto](figuras/f2_pareto_loro.png)

| GPU | erro médio | mediana | pior | custo (s/par) | gap fechado (média / mediana) |
|---|---|---|---|---|---|
| oráculo (VBS) | 0,504 | 0,391 | 3,36 | 0,47 | 1 / 1 |
| **híbrido LGBM PAR+VOO+inliers, SP→SIFT** | **0,654** | **0,479** | 3,07 | 0,86 | **0,10 / 0,20** |
| híbrido LGBM só inliers | 0,651 | 0,498 | 3,06 | 0,96 | 0,12 / 0,03 |
| cascata por nº de inliers (limiar fixo) | 0,659 | 0,502 | 3,07 | 1,02 | 0,07 / 0 |
| SIFT fixo (SBS) | 0,671 | 0,502 | 3,07 | 0,84 | 0 / 0 |
| seletor a priori RF | 0,846 | 0,702 | 3,07 | 0,55 | −1,05 |
| fusão (mediana dos 6) | 1,081 | 0,501 | 12,9 | 2,48 | −2,5 |
| seletor a priori LGBM (todas) | 2,150 | 0,868 | 42,0 | 0,37 | −8,9 |
| SuperPoint fixo | 1,660 | 0,793 | 13,5 | 0,20 | — |

| CPU (ORB/AKAZE/SIFT) | erro médio | mediana | pior | custo | custo rel. ao SIFT |
|---|---|---|---|---|---|
| oráculo | 0,571 | 0,433 | 3,20 | 0,56 | 0,67 |
| SIFT fixo (SBS) | 0,671 | 0,502 | 3,07 | 0,84 | 1,00 |
| híbrido LGBM só inliers, AKAZE→SIFT (precisão) | 0,734 | 0,570 | 3,07 | 0,58 | **0,68** |
| híbrido LGBM só inliers (econômico) | 0,781 | 0,598 | 3,07 | 0,47 | **0,56** |
| cascata por inliers (econômico) | 0,756 | 0,622 | 3,07 | 0,65 | 0,77 |
| AKAZE fixo | 2,498 | 0,663 | 37,7 | 0,28 | 0,33 |

![celulas](figuras/f6_celulas_loro.png)

### 3.3 Rotas novas
![rotas GPU](figuras/f4_rotas_novas_GPU.png)

| erro relativo final (%) — GPU | CHAMPAIGN_GRANDE | VARSOB_FLORESTA | VARSOB_URBANO | **VARSOB_CHAMPAIGN** |
|---|---|---|---|---|
| melhor descritor fixo (a posteriori) | 0,20 (MF) | 0,58 (SIFT) | 6,2 (SP) | 2,62 (SIFT) |
| SIFT fixo (SBS) | 1,31 | 0,58 | 59,2 | 2,62 |
| **híbrido proposto (precisão)** | **1,17** | 0,63 | 59,2 | **2,62** |
| híbrido proposto (econômico) | **0,96** | 1,03 | 59,2 | **2,59** |
| seletor a priori LGBM PAR+VOO | 1,32 | 0,78 | 59,1 | 15,3 |
| fusão (mediana dos 6) | 0,89 | 0,68 | 2,39 | 25,1 |
| oráculo | 1,28 | 0,63 | 1,07 | 2,44 |
| custo (s/par): SIFT / híbrido | 0,30 / 0,33 / 0,30 | 1,05 / 1,01 / 0,80 | 0,60 / 0,54 | 0,35 / **0,29 / 0,26** |

O oráculo por par nem sempre é a melhor trajetória (CHAMPAIGN_GRANDE: 1,28% contra 0,96% do
híbrido), porque minimizar o erro de cada par não minimiza o erro acumulado (os erros têm sinal e
se compensam). Isso está previsto na literatura: o VBS é uma referência, não um limite rígido.

![traj](figuras/f5_trajetoria_varsob_champaign.png)

*Fig. 5: VARSOB_CHAMPAIGN (confirmação). O híbrido escala 48% dos pares, exatamente os trechos de
sobreposição baixa e as curvas (P(falha SP) em laranja). SP e MF fixos colapsam nos picos de erro
dos pares 21, 30 e 49.*

Figuras extras: `figuras/f5b_trajetoria_champaign_grande.png` (escala 33% dos pares) e
`figuras/f5c_trajetoria_varsob_urbano.png` (o caso em que o SIFT falha e o híbrido herda).

### 3.4 Ideias testadas e rejeitadas na validação
Estas duas ideias saíram da análise das falhas nas rotas novas. Para não ajustar no teste, foram
avaliadas primeiro só no leave-one-route-out, onde **foram rejeitadas**, e por isso não entram na
proposta:
- **Abstenção** (não estimar o par quando a sobreposição a priori < s_min: proa mantida, passo do
  plano). Qualquer s_min ≥ 10% piorou o treino de 0,6% para 3,9–10,7%, porque abster numa curva
  perde a guinada inteira. O treino escolheu s_min = 0. Também não há dados para aprender a
  abstenção: só 27 pares em 5124 em que "não estimar" seria melhor.
- **Escalar para a mediana de 3 descritores** em vez do SIFT: o pior caso subiu de 3,1% para 9,0%.

### 3.5 Atualização de 2026-12-18: 56 sequências e híbrido com mais descritores
O estudo de altitude do URBANO já estava capturado e rodado desde 2026-10-16 (§12.6c do
`resultados_experimentos.md`). As 16 sequências dele entraram no leave-one-route-out, que passou
de 40 para **56 sequências (28 por rota, agora balanceado)**. O replay continua reproduzindo o
pipeline (diferença máxima de 30 m na ALTITUDE). Os dados de 40 sequências estão guardados em
`dados/_40seq_2026-12-17/`. Script: `scripts/avaliar_v4.py`, políticas em `scripts/politicas_v4.py`.
Todas usam LightGBM com as características LEVE (PAR + VOO) e os inliers do descritor barato.

Variantes testadas, cada uma mudando uma coisa no híbrido:
- **H2 a>b**: o híbrido de dois níveis com outros pares (barato a, alvo b);
- **H_MELHOR**: roda o SuperPoint e, se escalar, vai para o candidato com menor risco previsto
  entre AKAZE, SIFT, LoFTR e MatchFormer (um classificador por candidato);
- **C3 a>b>c**: cascata de três níveis, com um classificador por nível;
- **CONS a+b>c**: roda dois descritores baratos sempre e dá ao classificador a discordância de
  guinada e de distância entre eles; escala para c se o risco passar do limiar.

| GPU (56 seq.) | média | mediana | pior | custo rel. SIFT | gap fechado (média/mediana) |
|---|---|---|---|---|---|
| oráculo (VBS) | 0,421 | 0,281 | 3,36 | 0,65 | 1 / 1 |
| **H2 SP>SIFT [precisão]** | **0,586** | **0,428** | 3,07 | 1,07 | **0,18 / 0,31** |
| CONS SP+LoFTR>SIFT [precisão] | 0,605 | 0,504 | 3,03 | 1,17 | 0,08 / −0,05 |
| SIFT fixo (SBS) | 0,622 | 0,494 | 3,07 | 1,00 | 0 / 0 |
| C3 SP>AKAZE>SIFT [precisão] | 0,645 | 0,505 | 3,07 | 0,92 | −0,11 / −0,05 |
| H2 LoFTR>SIFT [precisão] | 0,645 | 0,522 | 3,07 | 0,81 | −0,12 / −0,13 |
| H2 LoFTR>SIFT [econômico] | 0,725 | 0,508 | 3,07 | 0,57 | −0,52 / −0,07 |
| H_MELHOR SP>{AKAZE,SIFT,LoFTR,MF} | 0,733 | 0,519 | 5,05 | 0,98 | −0,56 / −0,12 |
| H2 SP>MF | 0,763 | 0,604 | 4,27 | 0,78 | — |
| H2 SP>LoFTR | 1,232 | 0,645 | 13,1 | 0,48 | — |
| H2 SP>AKAZE | 2,562 | 0,784 | 48,4 | 0,35 | — |

| CPU (ORB/AKAZE/SIFT, 56 seq.) | média | mediana | pior | custo rel. SIFT |
|---|---|---|---|---|
| CONS ORB+AKAZE>SIFT [precisão] | 0,614 | 0,465 | 3,07 | 1,28 |
| SIFT fixo | 0,622 | 0,494 | 3,07 | 1,00 |
| H2 ORB>SIFT [precisão] | 0,630 | 0,486 | 3,07 | 1,16 |
| H2 AKAZE>SIFT [precisão] | 0,663 | 0,530 | 3,07 | 0,85 |
| H2 AKAZE>SIFT [econômico] | 0,687 | 0,556 | 3,07 | 0,78 |
| C3 ORB>AKAZE>SIFT | 0,72–0,73 | 0,57–0,61 | 3,07 | 0,97–1,04 |

Leitura:
- **Mais descritores não ajudaram.** O melhor continua sendo o híbrido de dois níveis SP>SIFT. Com
  56 sequências, ele melhora o SIFT em média (0,586 contra 0,622%) e mediana (0,428 contra
  0,494%) pelo mesmo custo (1,07×), mas com o limiar "precisão" ele escala 66% dos pares. O ganho
  vem quase todo do estudo de altitude (rotas retas: FLORESTA 0,55 contra 0,62%; URBANO 0,43
  contra 0,50%), onde o SuperPoint acerta os pares fáceis melhor que o SIFT. Na campanha principal
  empata e no estudo de sobreposição fica 0,01–0,04 p.p. pior.
- **O alvo da escalada tem de ser o SIFT.** Escalar para AKAZE, LoFTR ou MatchFormer, mais
  baratos, piora muito: eles falham nos mesmos pares difíceis (sobreposição baixa) em que o
  SuperPoint falha, e o SIFT é o único que aguenta até ~10–20% (estudo de sobreposição). Escolher
  o alvo por risco previsto (H_MELHOR) também piora: os classificadores não ordenam bem os
  descritores robustos entre si.
- **Cascata de três níveis e consenso entre dois baratos não superam o de dois níveis.** O
  consenso SP+LoFTR fica perto (0,605%), mas custa 17% a mais que o SIFT.
- **CPU:** nenhuma política bate o SIFT com custo menor. O AKAZE>SIFT economiza 15–22% do tempo
  com 7–10% a mais de erro médio (na versão de 40 sequências era 44% do tempo com 16% a mais).
- **Descritores novos:** ver 3.6.

### 3.6 Descritores novos: ALIKED e DISK (com LightGlue)
Rodados só no branch (`detectors.py::AlikedDetector/DiskDetector`, runner
`scripts/rodar_aliked_disk.py`), com o mesmo protocolo dos neurais da dissertação: orçamento de
10 000 pontos, LightGlue no modo completo, `inference_mode`, correção de cópia assíncrona,
`yaw_filter` desligado, GPU. Os outros parâmetros ficaram no padrão da biblioteca (sem OFAT).
Saída em `results/_seletor/{ALIKED_GPU,DISK_GPU}/`, fora dos resultados oficiais. Foram 116
execuções sem erro (~112 min). Pares pulados (menos de 8 casamentos) só na sobreposição mais baixa
(N9–N10); por isso uma sequência (SOBREP/URBANO/N10) sai da comparação com 8 descritores, que fica
com **55 sequências**. Para entrar no pool: `SELETOR_POOL8=1` (arquivos com sufixo `_8`).

Campanha principal (14 células), erro relativo final:

| | SIFT | SuperPoint | ALIKED | DISK |
|---|---|---|---|---|
| mediana | **0,348%** | 0,760% | 0,463% | 0,529% |
| pior | **0,70%** | 1,79% | 1,16% | 1,23% |
| s/quadro (mediana, todas as seq.) | 0,684 | 0,224 | 0,322 | 0,648 |

Nas 55 sequências (inclui sobreposição baixa e altitude), fixos: SIFT 0,603% de média,
DISK 0,857%, ALIKED 1,082% (pior caso 14,6%, na sobreposição baixa). Os dois ficam entre o
SuperPoint e o SIFT: o ALIKED custa ~1,4× o SuperPoint e erra menos que ele na campanha; o DISK
custa quase o mesmo que o SIFT e é pior que ele.

Híbridos com 8 descritores (GPU, 55 sequências):

| | média | mediana | pior | custo rel. SIFT |
|---|---|---|---|---|
| oráculo (8 descritores) | 0,406 | 0,283 | 2,77 | 0,72 |
| **H2 SP>SIFT [econômico]** | **0,553** | 0,479 | 3,01 | 1,07 |
| **H2 SP>SIFT [precisão]** | 0,558 | **0,430** | 3,07 | 1,10 |
| CONS SP+ALIKED>SIFT | 0,568 | 0,474 | 3,07 | 1,31 |
| H2 DISK>SIFT | 0,596 | 0,468 | 2,99 | 1,05 |
| SIFT fixo | 0,603 | 0,489 | 3,07 | 1,00 |
| H2 ALIKED>SIFT [precisão] | 0,653 | 0,548 | 3,07 | 0,78 |
| H_MELHOR SP>{SIFT,ALIKED,DISK} | 0,659 | 0,496 | 3,68 | 0,89 |
| C3 SP>ALIKED>SIFT | 0,679 | 0,497 | 3,78 | 0,72 |
| H2 SP>DISK | 0,789 | 0,483 | 6,25 | 0,86 |
| H2 SP>ALIKED | 1,019 | 0,613 | 14,4 | 0,50 |

- **Os descritores novos não mudam a conclusão.** O melhor continua sendo SP>SIFT, agora fechando
  23–25% do intervalo até o oráculo na média, pelo custo do SIFT.
- Como **alvo**, ALIKED e DISK falham nos mesmos pares de sobreposição baixa que o SuperPoint
  (SP>ALIKED: pior caso 14%); o SIFT segue sendo o único alvo seguro.
- Como **barato**, o ALIKED dá a melhor economia entre as opções que não colapsam: ALIKED>SIFT
  custa 0,78× o SIFT com 8% a mais de erro médio. Não supera o SP>SIFT em precisão.
- Ressalva: ALIKED e DISK estão com parâmetros padrão, sem a OFAT que os outros receberam; um
  limiar de detecção ajustado pode melhorar os dois.

### 3.7 Validação em três cenas novas (2026-12-20)
Critérios fixados antes dos resultados (basta um): textura com AUC >= 0,65; híbrido com erro significativamente menor que o
SIFT; ou híbrido sem diferença de erro e com >= 15 % menos tempo.

**Primeira avaliação** (18 sequências reamostradas, parâmetros do URBANO): nenhum critério atendido.
**Segunda avaliação** (87 sequências de gravações reais, parâmetros otimizados em cada rota, `--real`):

| Política (ajuste nas 56 sequências) | Erro médio % | Mediana % | s/par | p contra o SIFT |
|---|---|---|---|---|
| SIFT | 2,647 | 0,805 | 0,742 | |
| SuperPoint+SIFT, precisão | 2,542 | 0,824 | 0,767 | 0,035 |
| SuperPoint+SIFT, econômico | 2,521 | 0,850 | 0,710 | 0,059 |
| AKAZE+SIFT | 4,749 | 0,960 | 0,660 | 0,026 (pior) |
| SuperPoint sozinho | 3,274 | 1,261 | 0,159 | 0,010 (pior) |
| Escolha ideal | 2,019 | 0,562 | 0,472 | 0,026 |

- Textura: AUC 0,51 a 0,54. Plano de voo 0,69 a 0,86; *inliers* 0,81 a 0,90.
- O SuperPoint+SIFT atende por pouco ao segundo critério, mas o ganho não se sustenta: são 8 comparações sem correção
  (Bonferroni: p = 0,28); a diferença mediana é zero; duas das cinco sementes dão p > 0,05; não há ganho nos sete Machs
  (p = 0,50), só nas retas de altitude; e, com cinco cenas deixando uma fora, ele é **pior** que o SIFT (p = 0,002).
- Conclusão: o resultado da dissertação (o híbrido empata com o SIFT) fica como está.
- O recálculo usa a distância real no par 0 e o pipeline não (`first_step_gps_seed: false`). Daí as linhas
  `REPLAY DIVERGE`, nas sequências mais curtas; todas as políticas recebem o mesmo tratamento.

## 4. Ameaças à validade
- Só duas cenas de treino. O leave-one-route-out é o teste mais duro possível, mas é uma amostra
  de 2. A conclusão "a textura não generaliza" vale para floresta ↔ cidade. Com mais cenas, um
  seletor a priori pode passar a funcionar.
- O ground truth das rotas CHAMPAIGN tem erro comum de 2 a 8° nas curvas, em todos os descritores
  (provável defasagem de captura na geometria antiga). Isso afeta todas as políticas igualmente.
- VARSOB reaproveita as imagens do Mach 0.5. Por isso cada VARSOB foi testada com o modelo
  treinado só na *outra* cena. A reamostragem não representa voo realizável (mesma ressalva do
  estudo de sobreposição).
- O custo de troca de descritor (+50% do tempo) é uma aproximação. Na prática, ainda há
  sobrecarga de manter dois modelos na memória da GPU.
- As características de textura custam 61 ms/par. A versão recomendada (PAR+VOO+inliers) custa
  ~2 ms.
- Um único run por ponto. Diferenças abaixo de ~0,05 p.p. estão no ruído.

## 5. Próximos passos, se quiser levar adiante
1. **Rota nova capturada de propósito, heterogênea** (floresta → cidade → água → agrícola, p. ex.
   saindo de Manaus e cruzando o Rio Negro), com velocidade variável. É o caso em que o melhor
   descritor muda ao longo da rota e o seletor tem mais espaço. Exige captura no Google Earth.
2. Trocar o destino do escalonamento de "SIFT" por "o descritor de menor risco previsto entre os
   robustos" e validar no leave-one-route-out.
3. Juntar ao híbrido a ideia de adaptar o limiar do filtro de qualidade à sobreposição esperada,
   que já aparece no estudo de guinada.

## 6. Arquivos
- Código: `seletor_descritor/scripts/`:
  - `dados.py`: carregamento e replay;
  - `caracteristicas.py`;
  - `seletor.py` e `politicas.py`: modelos e políticas v2;
  - `politicas_v3.py`: as extensões rejeitadas;
  - `avaliar_v2.py`: leave-one-route-out;
  - `avaliar_rotas_novas.py`;
  - `avaliar_v3.py`;
  - `analise_caracteristicas.py`;
  - `figuras.py`;
  - `rodar_rotas_teste.py`: execução dos 6 descritores nas rotas novas.
- Dados: `seletor_descritor/dados/` (`pares.csv`, `caracteristicas_pares.csv`,
  `v2_loro_celulas.csv`, `v2_loro_resumo.csv`, `rotas_novas_celulas.csv`, `carac_*.csv`,
  `arvore_*.txt`, `rotas_teste_resumo.csv`).
- Execuções novas (fora de `results/` oficiais, com prefixo `_`):
  - `Tese/rotas_quadradas/CHAMPAIGN*/mach_1.0/results/_seletor/`;
  - `Tese/rotas_quadradas/{FLORESTA,URBANO,CHAMPAIGN_GRANDE}/_estudo_seletor/varsob/`.
- Revisão de literatura (38 referências novas conferidas, com BibTeX):
  `seletor_descritor/docs/revisao_literatura.md` e `docs/ref_novas.bib`.
- Ambiente de análise: `seletor_descritor/.venv-ml` (scikit-learn/LightGBM), separado do venv do
  pipeline para não mexer nas versões do numpy que a campanha usa.
