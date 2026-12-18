# Revisão de literatura: seletor automático de descritor

Data: 2026-12-17. Escopo: fundamentar as decisões de método do seletor que, a cada par
de quadros, escolhe o descritor (ORB, AKAZE, SIFT, SuperPoint+LightGlue, LoFTR,
MatchFormer) a partir de características da imagem, por classificador ou por cascata
de confiança.

**Como as referências foram conferidas.** Cada item tem metadados confirmados no
Crossref (`api.crossref.org/works/<DOI>`) ou na página do arXiv / PMLR / JMLR /
NeurIPS / MDPI aberta nesta sessão. Onde algum campo não veio no registro consultado
(volume de série, número), isso está dito no comentário da entrada BibTeX. Conteúdo
citado entre aspas foi lido na página ou no PDF. Os PDFs completos só foram lidos para
Lindauer et al. (2019); para os demais, o que se afirma sobre o conteúdo vem do resumo.
Nenhuma referência ficou NÃO CONFIRMADA na lista final; um candidato (Byrne et al.,
JARS, avaliação de detectores em datasets de VANT) foi descartado porque o servidor
não respondeu e não deu para conferir.

Chaves já existentes no `referencias.bib` e reaproveitadas aqui: `jin2021imw`,
`spagnolo2026evaluation`, `song2024satellitefeatures`, `du2024feature`,
`kolodiazhnyi2022local`, `wasala2025hardware`, `lindenberger2023lightglue`,
`czitrom1999ofat`, `murartal2015orbslam`.

---

## 1. Seleção de algoritmos por instância

**O que a literatura estabelece.** O problema foi formalizado por Rice (1976): espaço
de problemas, espaço de features extraídas da instância, espaço de algoritmos e espaço
de desempenho, e um mapeamento de features para algoritmo. A premissa empírica, nas
palavras de Kerschke et al. (2019), é que "for practically any computational problem
that has been intensely studied, different instances are best solved using different
algorithms". Os levantamentos (Kotthoff 2016; Kerschke et al. 2019) descrevem três
formas de montar o seletor: classificação direta do melhor algoritmo, regressão do
desempenho de cada algoritmo seguida de argmin (a do SATzilla, Xu et al. 2008, apoiada
em modelos empíricos de dificuldade de Leyton-Brown et al. 2009), e classificação par a
par. A avaliação padronizada vem do ASlib (Bischl et al. 2016) e das competições
(Lindauer et al. 2019), que comparam sempre contra duas referências: o **SBS** (*single
best solver*, o algoritmo de melhor desempenho agregado no treino, "what can be achieved
without algorithm selection") e o **VBS** (*virtual best solver*, "also called oracle
performance", escolhe o melhor em cada instância sem custo). A métrica é a lacuna
normalizada, `m̂ = (m_s − m_VBS)/(m_SBS − m_VBS)` (0 = oráculo, 1 = igual ao SBS, >1 =
pior que sempre usar o SBS); a "fração do gap fechado" é `1 − m̂`. Lindauer et al.
também usam a penalidade de má classificação (o custo extra em relação ao melhor
algoritmo na instância) e avisam que o tempo de cálculo das features "has to be taken
into account".

**Decisões para o nosso método.**
- Definir, por par de quadros, um custo `m(d, par)` para cada descritor `d` (erro de
  guinada `|YAW_EST − YAW_REAL|`, erro de deslocamento, ou um custo combinado), já
  medido nas 112 execuções. O VBS é o mínimo por par; o SBS é o descritor com menor
  custo agregado no conjunto de treino (pelos resultados atuais, provavelmente SIFT na
  mediana do erro relativo, mas tem de ser recalculado em cada dobra).
- Reportar sempre **SBS, VBS, seletor, e a fração do gap fechado**, mais a acurácia de
  classificação só como métrica secundária: acertar o rótulo importa menos que o custo
  de errar (penalidade de má classificação). Se o VBS e o SBS ficarem muito próximos
  (`m_SBS/m_VBS` perto de 1), o seletor não tem espaço para ganhar e isso deve ser dito.
- Testar as duas formulações: classificação do melhor descritor e regressão do custo
  por descritor com argmin (a do SATzilla e de Holtz et al. 2016).
- Incluir o custo das features e do próprio seletor no tempo por quadro.
- Métrica final na trajetória: erro relativo à distância percorrida (a da campanha),
  com o par-a-par como métrica de treino.

## 2. Seleção ou troca de detector/descritor em VO e avaliações em imagens aéreas

**O que a literatura estabelece.** O precedente mais direto é Holtz et al. (2016):
um conjunto de algoritmos de VO e um *Random Forest regressor* que prevê o erro de cada
um a partir de features da entrada, trocando para o de menor erro previsto. O ganho
sobre o melhor algoritmo isolado foi modesto (−3,5% em translação, −4,3% em ângulo) e
grande sobre o pior (−39,4% e −20,1%). Ferrarini et al. (2016) escolhem o detector mais
repetível conforme o tipo e a intensidade da transformação estimada na imagem. Nascivera
et al. (2026, preprint) adaptam online os parâmetros do *front-end* (limiar do FAST,
janela do KLT, limiar do RANSAC) com uma política de RL condicionada à imagem, com
redução de até 8% no ATE e de até 57% no tempo. As avaliações comparativas mostram que
não há vencedor universal e que o desempenho depende da cena e da transformação
(Gauglitz et al. 2011 para rastreamento; Tareen e Saleem 2018 para SIFT/SURF/KAZE/
AKAZE/ORB/BRISK; `jin2021imw` para casamento com linha de base larga). Em imagens aéreas,
Ferrarini et al. (2019) mostram que em hardware embarcado limitado é preciso trocar
precisão por custo; `spagnolo2026evaluation` e `song2024satellitefeatures` são as
avaliações aéreas/satelitais já citadas na dissertação.

**Decisões para o nosso método.**
- Holtz et al. (2016) é o baseline conceitual a citar e a reproduzir: RF de regressão
  do erro por descritor + argmin. O ganho que eles acharam sobre o melhor algoritmo
  isolado (poucos %) é a expectativa realista para nós; o ganho grande é contra o pior.
- Não há na literatura encontrada um seletor de **descritor** por par para VO aérea
  nadir: isso é a contribuição, e deve ser enunciado com cuidado ("não encontramos"),
  não como "inédito".
- Comparar também com uma alternativa de ajuste de parâmetros (Nascivera et al. 2026):
  mostra que escolher entre descritores é uma das formas de adaptação, não a única.

## 3. Previsão de desempenho de casamento a partir da imagem

**O que a literatura estabelece.** Hartmann et al. (2014) mostram que dá para prever,
antes do casamento, quais pontos vão casar, e que a resposta do detector não é o melhor
critério. Mousavi et al. (2021) usam entropia, saliência e coeficiente de textura para
escolher pontos em pares de imagens de VANT. Zhang et al. (2017) usam uma métrica de
qualidade baseada em gradiente para escolher a exposição que favorece a VO, ou seja,
gradiente como indicador de desempenho de VO. Para as features da imagem inteira, os
descritores clássicos e bem definidos são: as estatísticas de co-ocorrência de níveis
de cinza de Haralick et al. (1973) (contraste, homogeneidade, energia, entropia,
correlação); a variância do Laplaciano como medida de nitidez (Pech-Pacheco et al.
2000; a comparação ampla de operadores está em Pertuz et al. 2013); a inclinação do
espectro de potência radial, que em imagens naturais segue aproximadamente 1/f² com
variação entre imagens (van der Schaaf e van Hateren 1996) e separa categorias de cena
(Torralba e Oliva 2003); e a contagem de cantos pelo critério do menor autovalor (Shi e
Tomasi 1994).

**Decisões para o nosso método.**
- Vetor de features por par, todas baratas e com referência: (i) GLCM de Haralick
  (contraste, homogeneidade, energia, entropia, correlação), (ii) entropia do
  histograma, (iii) variância do Laplaciano e energia do gradiente, (iv) inclinação e
  energia de alta frequência do espectro de potência, (v) densidade de cantos de
  Shi-Tomasi (e, se barato, contagem FAST), (vi) cobertura do solo (MapBiomas, já no
  bib como `souza2020mapbiomas`), (vii) sobreposição esperada a priori pela velocidade
  e AGL (os estudos de sobreposição da dissertação mostram que é o fator dominante
  perto do limiar; `jin2021imw` usa co-visibilidade como medida de dificuldade).
- Calcular as features em resolução reduzida e medir o tempo delas (ver tópico 7).
- Usar as features do par (quadro *t* e *t+1*, ou a diferença) e não só de um quadro.

## 4. Introspecção e previsão de falha

**O que a literatura estabelece.** Daftry et al. (2016) propõem aprender a prever a
falha de um sistema de visão direto da entrada do sensor, demonstrado em voo autônomo
de micro-VANT. Gurău et al. (2018) preveem o desempenho da percepção a partir da
experiência acumulada no mesmo lugar, antes de rodar a tarefa. IV-SLAM (Rabiee e Biswas
2021) aprende um modelo de ruído das features dependente do contexto da imagem, de
forma autossupervisionada, e com isso reduz erro e falhas de rastreamento. Holtz et al.
(2016) também é introspecção: prevê o erro de cada VO.

**Decisões para o nosso método.**
- Duas fontes de sinal, que devem ser comparadas separadamente: **a priori** (features
  da imagem, antes de casar) e **a posteriori** (número de inliers, razão de inliers,
  confiança do casamento, depois de rodar um descritor barato). A cascata usa o segundo
  tipo; o classificador puro usa o primeiro. O estudo de sobreposição já mostrou que os
  inliers caem antes do erro subir, o que sustenta usar inliers como gatilho de
  escalonamento.
- O rótulo de treino sai da própria campanha (autossupervisão, como no IV-SLAM): o
  ground truth de guinada e deslocamento por par já existe nos CSVs.

## 5. Ensembles e fusão como alternativa à seleção

**O que a literatura estabelece.** A mistura de especialistas (Jacobs et al. 1991;
revisão de Yuksel et al. 2012) combina especialistas por meio de uma rede de
*gating* que depende da entrada; a seleção dura é o caso-limite em que o *gating* põe
peso 1 num só. Dietterich (2000) explica por que ensembles reduzem erro quando os
membros erram de forma diferente. Na VO, Holtz et al. (2016) escolheram trocar em vez
de fundir.

**Decisões para o nosso método.**
- Incluir dois baselines de fusão, baratos de calcular com os dados que já existem: a
  **mediana das guinadas** estimadas pelos descritores no par, e a média ponderada pela
  confiança (inliers). Se a mediana dos *k* descritores bater o seletor, o argumento a
  favor do seletor vira só custo, e isso tem de aparecer.
- O custo da fusão é a soma dos tempos dos descritores; o da seleção é o de um só mais
  o das features. Reportar ambos.

## 6. Classificadores tabulares, importância e validação

**O que a literatura estabelece.** Random forest (Breiman 2001) e gradient boosting
(Friedman 2001; XGBoost, Chen e Guestrin 2016) são as escolhas padrão para dados
tabulares de tamanho médio; Grinsztajn et al. (2022) mostram que modelos de árvore
continuam melhores que redes profundas nesse regime (~10 mil amostras). A importância
por impureza do RF é enviesada a favor de variáveis contínuas ou com muitas categorias
(Strobl et al. 2007); a importância por permutação, formalizada como *model reliance*
por Fisher et al. (2019), é a alternativa. Roberts et al. (2017) recomendam validação
cruzada em blocos "wherever dependence structures exist in a dataset", porque a
validação aleatória superestima o desempenho quando há autocorrelação temporal ou
espacial.

**Decisões para o nosso método.**
- Modelos: RF e gradient boosting como principais; uma rede pequena (MLP) só como
  comparação, sem expectativa de vencer.
- Validação: **leave-one-group-out**, com grupo = rota (FLORESTA/URBANO) e, dentro de
  cada rota, grupo = Mach (sequência inteira). Pares consecutivos são quase iguais;
  dividir por par vaza informação. Testar a generalização entre cenários (treina numa
  rota, testa na outra) como o caso mais duro.
- Importância: por permutação, calculada na dobra de teste; reportar a impureza só com
  a ressalva de Strobl et al. Lembrar que features correlacionadas (GLCM e gradiente)
  dividem a importância entre si.

## 7. Seleção sensível a custo

**O que a literatura estabelece.** A cascata de Viola e Jones (2001) é o modelo clássico
de rodar primeiro o estágio barato e só passar adiante o que ele não resolve. Bolukbasi
et al. (2017) aprendem políticas de saída antecipada e de escolha de rede, com até 2,8×
menos tempo e perda de acurácia abaixo de 1%. Taylor et al. (2018) treinam offline um
modelo que escolhe, por entrada, qual rede rodar num Jetson TX2, com +7,52% de acurácia
e 1,8× menos tempo frente à rede mais capaz sozinha. Ferrarini et al. (2019) mostram o
compromisso precisão × custo dos descritores em VANT. Lindauer et al. (2019) exigem
que o custo das features entre na avaliação. Na dissertação, `du2024feature`,
`kolodiazhnyi2022local` e `wasala2025hardware` já dão o custo dos descritores em
hardware limitado.

**Decisões para o nosso método.**
- Avaliar o seletor como uma **fronteira de Pareto** erro × tempo por quadro, com
  SBS, VBS, cada descritor isolado, a fusão e o seletor no mesmo gráfico.
- Função objetivo com penalidade de custo: `custo = erro + λ·tempo`, varrendo λ, ou
  restrição explícita de tempo disponível por quadro (expressão preferida pelo Leandro).
- A cascata (ORB ou AKAZE → SIFT/LoFTR quando os inliers caem) é o análogo direto de
  Viola-Jones e de Bolukbasi et al.; o limiar de escalonamento deve ser escolhido na
  validação, não no teste.
- O tempo das features e do classificador entra no tempo do seletor.

---

## Tabela de referências

| Chave | Autores | Ano | Título | Venue | DOI / arXiv | No `referencias.bib`? | O que sustenta |
|---|---|---|---|---|---|---|---|
| rice1976algorithm | Rice | 1976 | The Algorithm Selection Problem | Advances in Computers 15 | 10.1016/S0065-2458(08)60520-3 | não | Formalização do problema de seleção (features → algoritmo) |
| kotthoff2016algorithm | Kotthoff | 2016 | Algorithm Selection for Combinatorial Search Problems: A Survey | LNCS, Data Mining and Constraint Programming | 10.1007/978-3-319-50137-6_7 (arXiv:1210.7959) | não | Formulações do seletor (classificação, regressão, par a par) |
| kerschke2019automated | Kerschke, Hoos, Neumann, Trautmann | 2019 | Automated Algorithm Selection: Survey and Perspectives | Evolutionary Computation 27(1) | 10.1162/evco_a_00242 | não | Premissa de complementaridade; levantamento atual |
| xu2008satzilla | Xu, Hutter, Hoos, Leyton-Brown | 2008 | SATzilla: Portfolio-based Algorithm Selection for SAT | JAIR 32 | 10.1613/jair.2490 | não | Seleção por regressão do desempenho de cada algoritmo |
| leytonbrown2009empirical | Leyton-Brown, Nudelman, Shoham | 2009 | Empirical Hardness Models | Journal of the ACM 56(4) | 10.1145/1538902.1538906 | não | Prever desempenho a partir de features da instância |
| bischl2016aslib | Bischl et al. | 2016 | ASlib: A Benchmark Library for Algorithm Selection | Artificial Intelligence 237 | 10.1016/j.artint.2016.04.003 | não | Protocolo padronizado de avaliação de seletores |
| lindauer2019algorithm | Lindauer, van Rijn, Kotthoff | 2019 | The Algorithm Selection Competitions 2015 and 2017 | Artificial Intelligence 272 | 10.1016/j.artint.2018.10.004 (arXiv:1805.01214) | não | Definição de SBS, VBS e do gap normalizado; custo das features |
| holtz2016learning | Holtz, Maturana, Scherer | 2016 | Learning a Context-Dependent Switching Strategy for Robust Visual Odometry | FSR 2015, STAR | 10.1007/978-3-319-27702-8_17 | não | Precedente direto: RF prevê erro de cada VO e troca |
| ferrarini2016automatic | Ferrarini, Ehsan, Rehman, Leonardis, McDonald-Maier | 2016 | Automatic Selection of the Optimal Local Feature Detector | ICIAR 2016, LNCS | 10.1007/978-3-319-41501-7_32 (arXiv:1605.06094) | não | Escolha de detector conforme a condição da imagem |
| nascivera2026online | Nascivera, Bauersfeld, Delaune, Scaramuzza | 2026 | Online Adaptation of Visual Odometry Frontends with Image-Conditioned RL | preprint | arXiv:2603.21785 | não | Adaptação online do *front-end* condicionada à imagem |
| gauglitz2011evaluation | Gauglitz, Höllerer, Turk | 2011 | Evaluation of Interest Point Detectors and Feature Descriptors for Visual Tracking | IJCV 94(3) | 10.1007/s11263-011-0431-5 | não | Desempenho dos descritores depende da condição |
| tareen2018comparative | Tareen, Saleem | 2018 | A Comparative Analysis of SIFT, SURF, KAZE, AKAZE, ORB, and BRISK | iCoMET | 10.1109/ICOMET.2018.8346440 | não | Comparação clássica de custo e precisão dos descritores |
| ferrarini2019visual | Ferrarini et al. | 2019 | Visual Place Recognition for Aerial Robotics: Exploring Accuracy-Computation Trade-off for Local Image Descriptors | AHS 2019 | 10.1109/AHS.2019.00011 (arXiv:1908.00258) | não | Compromisso precisão × custo em VANT |
| jin2021imw | Jin et al. | 2021 | Image Matching Across Wide Baselines | IJCV 129(2) | 10.1007/s11263-020-01385-0 | **sim** (`jin2021imw`) | Nenhum método domina; co-visibilidade mede dificuldade |
| spagnolo2026evaluation | Spagnolo, Čehovin Zajc, Dobrevski | 2026 | Evaluation of Image Matching Methods for VO on UAVs | preprint | arXiv:2608.18624 | **sim** | Avaliação de casadores em VO de VANT nadir |
| song2024satellitefeatures | Song et al. | 2024 | Deep Learning Meets Satellite Images | ECCV-W | arXiv:2409.02825 | **sim** | Avaliação clássicos × aprendidos em imagem de satélite |
| hartmann2014predicting | Hartmann, Havlena, Schindler | 2014 | Predicting Matchability | CVPR | 10.1109/CVPR.2014.9 | não | Dá para prever o casamento antes de casar |
| haralick1973textural | Haralick, Shanmugam, Dinstein | 1973 | Textural Features for Image Classification | IEEE TSMC SMC-3(6) | 10.1109/TSMC.1973.4309314 | não | Features de textura GLCM |
| pechpacheco2000diatom | Pech-Pacheco, Cristóbal, Chamorro-Martínez, Fernández-Valdivia | 2000 | Diatom Autofocusing in Brightfield Microscopy: A Comparative Study | ICPR, v. 3 | 10.1109/ICPR.2000.903548 | não | Variância do Laplaciano como medida de nitidez |
| pertuz2013analysis | Pertuz, Puig, Garcia | 2013 | Analysis of Focus Measure Operators for Shape-from-Focus | Pattern Recognition 46 | 10.1016/j.patcog.2012.11.011 | não | Comparação ampla de medidas de foco/nitidez |
| vanderschaaf1996modelling | van der Schaaf, van Hateren | 1996 | Modelling the Power Spectra of Natural Images | Vision Research 36(17) | 10.1016/0042-6989(96)00002-8 | não | Inclinação ~1/f² do espectro varia entre imagens |
| torralba2003statistics | Torralba, Oliva | 2003 | Statistics of Natural Image Categories | Network 14(3) | 10.1088/0954-898X_14_3_302 | não | Espectro de potência separa categorias de cena |
| shi1994good | Shi, Tomasi | 1994 | Good Features to Track | CVPR | 10.1109/CVPR.1994.323794 | não | Critério de cantos (menor autovalor) |
| zhang2017active | Zhang, Forster, Scaramuzza | 2017 | Active Exposure Control for Robust VO in HDR Environments | ICRA | 10.1109/ICRA.2017.7989449 | não | Métrica de gradiente como indicador de desempenho de VO |
| mousavi2021using | Mousavi, Varshosaz, Remondino | 2021 | Using Information Content to Select Keypoints for UAV Image Matching | Remote Sensing 13(7) | 10.3390/rs13071302 | não | Entropia/textura predizem bons pontos em VANT |
| daftry2016introspective | Daftry, Zeng, Bagnell, Hebert | 2016 | Introspective Perception: Learning to Predict Failures in Vision Systems | IROS | 10.1109/IROS.2016.7759279 (arXiv:1607.08665) | não | Prever falha da visão direto da imagem (VANT) |
| gurau2018learn | Gurău, Rao, Tong, Posner | 2018 | Learn from Experience: Probabilistic Prediction of Perception Performance to Avoid Failure | IJRR 37(9) | 10.1177/0278364917730603 | não | Prever desempenho da percepção antes de executá-la |
| rabiee2021ivslam | Rabiee, Biswas | 2021 | IV-SLAM: Introspective Vision for SLAM | CoRL 2020, PMLR 155 | arXiv:2008.02760 | não | Ruído das features depende do contexto; rótulo autossupervisionado |
| jacobs1991adaptive | Jacobs, Jordan, Nowlan, Hinton | 1991 | Adaptive Mixtures of Local Experts | Neural Computation 3(1) | 10.1162/neco.1991.3.1.79 | não | Mistura de especialistas com *gating* dependente da entrada |
| yuksel2012twenty | Yuksel, Wilson, Gader | 2012 | Twenty Years of Mixture of Experts | IEEE TNNLS 23(8) | 10.1109/TNNLS.2012.2200299 | não | Revisão de MoE |
| dietterich2000ensemble | Dietterich | 2000 | Ensemble Methods in Machine Learning | MCS 2000, LNCS | 10.1007/3-540-45014-9_1 | não | Por que ensembles reduzem erro |
| breiman2001random | Breiman | 2001 | Random Forests | Machine Learning 45(1) | 10.1023/A:1010933404324 | não | Random forest |
| friedman2001greedy | Friedman | 2001 | Greedy Function Approximation: A Gradient Boosting Machine | Annals of Statistics 29(5) | 10.1214/aos/1013203451 | não | Gradient boosting |
| chen2016xgboost | Chen, Guestrin | 2016 | XGBoost: A Scalable Tree Boosting System | KDD | 10.1145/2939672.2939785 | não | Implementação de gradient boosting |
| grinsztajn2022why | Grinsztajn, Oyallon, Varoquaux | 2022 | Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data? | NeurIPS D&B | 10.52202/068431-0037 (arXiv:2207.08815) | não | Árvores > redes em dados tabulares médios |
| strobl2007bias | Strobl, Boulesteix, Zeileis, Hothorn | 2007 | Bias in Random Forest Variable Importance Measures | BMC Bioinformatics 8 | 10.1186/1471-2105-8-25 | não | Viés da importância por impureza |
| fisher2019all | Fisher, Rudin, Dominici | 2019 | All Models are Wrong, but Many are Useful | JMLR 20(177) | sem DOI (jmlr.org v20/18-760) | não | Importância por permutação (*model reliance*) |
| roberts2017cross | Roberts et al. | 2017 | Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure | Ecography 40(8) | 10.1111/ecog.02881 | não | Validação em blocos contra vazamento por autocorrelação |
| viola2001rapid | Viola, Jones | 2001 | Rapid Object Detection Using a Boosted Cascade of Simple Features | CVPR | 10.1109/CVPR.2001.990517 | não | Cascata: barato primeiro, caro só se necessário |
| bolukbasi2017adaptive | Bolukbasi, Wang, Dekel, Saligrama | 2017 | Adaptive Neural Networks for Efficient Inference | ICML, PMLR 70 | arXiv:1702.07811 | não | Política aprendida de escalonar para o modelo caro |
| taylor2018adaptive | Taylor, Sanz Marco, Wolff, Elkhatib, Wang | 2018 | Adaptive Deep Learning Model Selection on Embedded Systems | LCTES | 10.1145/3211332.3211336 | não | Seleção de modelo por entrada em embarcado (Jetson) |
| du2024feature | Du, Wang | 2024 | Feature Matching Comparison with Limited Computing Power Device | FIE | 10.1109/FIE61694.2024.10893161 | **sim** | Custo de ORB/AKAZE/SIFT em hardware limitado |
| kolodiazhnyi2022local | Kolodiazhnyi | 2022 | Local Feature Matching with Transformers for Low-End Devices | preprint | arXiv:2202.00770 | **sim** | Custo do LoFTR em Jetson |
| wasala2025hardware | Wasala et al. | 2025 | Hardware-Aware Feature Extraction Quantisation for Real-Time VO on FPGA | preprint | arXiv:2507.07903 | **sim** | SuperPoint em FPGA embarcado |

## Ressalvas de conferência

- Conteúdo além do resumo só foi lido no PDF de Lindauer et al. (2019). As demais
  afirmações de conteúdo vêm do resumo ou da página oficial; antes de citar um número
  específico no texto da dissertação, conferir no PDF (mesma regra já usada no
  `referencias.bib`).
- Campos que o registro consultado não trouxe estão marcados nos comentários do BibTeX:
  volume 15 de Rice (1976), subtítulo de Leyton-Brown et al. (2009), número do volume
  46 de Pertuz et al. (2013), volume LNCS 1857 de Dietterich (2000). Ano de Gurău et
  al.: 2018 impresso, 2017 online. IV-SLAM: conferência CoRL 2020, anais PMLR 2021.
- `nascivera2026online` é preprint sem revisão por pares.
- Candidato descartado: Byrne et al. (JARS, avaliação de detectores em datasets de VANT),
  servidor fora do ar, não conferido.

## Bloco BibTeX (entradas novas)

O mesmo conteúdo está em `ref_novas.bib`, nesta pasta.

```bibtex
% Entradas novas para o seletor automático de descritor (revisão de literatura
% de 2026-12-17). Metadados conferidos no Crossref (api.crossref.org/works/<DOI>)
% ou na página do arXiv/PMLR/JMLR/NeurIPS indicada em cada comentário.
% Nenhuma destas chaves existe em Dissertacao/LaTeX/Referencias/referencias.bib.

% ---------------------------------------------------------------------------
% 1. Seleção de algoritmos por instância
% ---------------------------------------------------------------------------

@incollection{rice1976algorithm,
  author    = {Rice, John R.},
  title     = {The Algorithm Selection Problem},
  booktitle = {Advances in Computers},
  volume    = {15},
  pages     = {65--118},
  publisher = {Elsevier},
  year      = {1976},
  doi       = {10.1016/S0065-2458(08)60520-3}
}
% Crossref: Advances in Computers, p. 65-118, 1976. Volume 15 é o da série
% (o registro do Crossref não traz o campo volume; conferir no PDF se citar).

@incollection{kotthoff2016algorithm,
  author    = {Kotthoff, Lars},
  title     = {Algorithm Selection for Combinatorial Search Problems: A Survey},
  booktitle = {Data Mining and Constraint Programming},
  series    = {Lecture Notes in Computer Science},
  pages     = {149--190},
  publisher = {Springer},
  address   = {Cham},
  year      = {2016},
  doi       = {10.1007/978-3-319-50137-6_7}
}
% Crossref (container: LNCS / Data Mining and Constraint Programming).
% Preprint em arXiv:1210.7959 (out. 2012).

@article{kerschke2019automated,
  author  = {Kerschke, Pascal and Hoos, Holger H. and Neumann, Frank and Trautmann, Heike},
  title   = {Automated Algorithm Selection: Survey and Perspectives},
  journal = {Evolutionary Computation},
  volume  = {27},
  number  = {1},
  pages   = {3--45},
  year    = {2019},
  doi     = {10.1162/evco_a_00242}
}
% Crossref. Resumo: "for practically any computational problem that has been
% intensely studied, different instances are best solved using different
% algorithms".

@article{xu2008satzilla,
  author  = {Xu, Lin and Hutter, Frank and Hoos, Holger H. and Leyton-Brown, Kevin},
  title   = {{SATzilla}: Portfolio-based Algorithm Selection for {SAT}},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {32},
  pages   = {565--606},
  year    = {2008},
  doi     = {10.1613/jair.2490}
}

@article{leytonbrown2009empirical,
  author  = {Leyton-Brown, Kevin and Nudelman, Eugene and Shoham, Yoav},
  title   = {Empirical Hardness Models: Methodology and a Case Study on Combinatorial Auctions},
  journal = {Journal of the ACM},
  volume  = {56},
  number  = {4},
  pages   = {1--52},
  year    = {2009},
  doi     = {10.1145/1538902.1538906}
}
% Crossref traz o título curto "Empirical hardness models"; o subtítulo é o da
% versão publicada no JACM (conferir no PDF antes de usar o subtítulo).

@article{bischl2016aslib,
  author  = {Bischl, Bernd and Kerschke, Pascal and Kotthoff, Lars and Lindauer, Marius and
             Malitsky, Yuri and Fr{\'e}chette, Alexandre and Hoos, Holger and Hutter, Frank and
             Leyton-Brown, Kevin and Tierney, Kevin and Vanschoren, Joaquin},
  title   = {{ASlib}: A Benchmark Library for Algorithm Selection},
  journal = {Artificial Intelligence},
  volume  = {237},
  pages   = {41--58},
  year    = {2016},
  doi     = {10.1016/j.artint.2016.04.003}
}

@article{lindauer2019algorithm,
  author  = {Lindauer, Marius and van Rijn, Jan N. and Kotthoff, Lars},
  title   = {The Algorithm Selection Competitions 2015 and 2017},
  journal = {Artificial Intelligence},
  volume  = {272},
  pages   = {86--100},
  year    = {2019},
  doi     = {10.1016/j.artint.2018.10.004}
}
% Crossref + texto do preprint (arXiv:1805.01214v2), Seção 2.4: define SBS
% ("individual algorithm performing best on all training instances") e VBS
% ("also called oracle performance"), e a lacuna normalizada
% m^_s = (m_s - m_VBS)/(m_SBS - m_VBS), 0 = VBS, 1 = SBS (Eq. 2). Também diz que
% o custo de calcular as features "has to be taken into account".

% ---------------------------------------------------------------------------
% 2. Seleção/troca de detector ou de algoritmo de VO; avaliações de descritores
% ---------------------------------------------------------------------------

@incollection{holtz2016learning,
  author    = {Holtz, Kristen and Maturana, Daniel and Scherer, Sebastian},
  title     = {Learning a Context-Dependent Switching Strategy for Robust Visual Odometry},
  booktitle = {Field and Service Robotics (FSR 2015)},
  series    = {Springer Tracts in Advanced Robotics},
  pages     = {249--263},
  publisher = {Springer},
  address   = {Cham},
  year      = {2016},
  doi       = {10.1007/978-3-319-27702-8_17}
}
% Crossref + página do CMU RI (publications.ri.cmu.edu). Random Forest
% regressor prevê o erro de cada algoritmo de VO a partir de features da
% entrada e troca para o melhor; -3,5% (translação) e -4,3% (ângulo) de erro
% relativo frente ao melhor algoritmo isolado.

@incollection{ferrarini2016automatic,
  author    = {Ferrarini, Bruno and Ehsan, Shoaib and Rehman, Naveed Ur and Leonardis, Ale{\v{s}} and McDonald-Maier, Klaus D.},
  title     = {Automatic Selection of the Optimal Local Feature Detector},
  booktitle = {Image Analysis and Recognition (ICIAR 2016)},
  series    = {Lecture Notes in Computer Science},
  pages     = {284--289},
  publisher = {Springer},
  address   = {Cham},
  year      = {2016},
  doi       = {10.1007/978-3-319-41501-7_32}
}
% Crossref + arXiv:1605.06094: estima o tipo e a intensidade da transformação
% que afeta a imagem e escolhe o detector mais repetível nessas condições.

@misc{nascivera2026online,
  author       = {Nascivera, Simone and Bauersfeld, Leonard and Delaune, Jeff and Scaramuzza, Davide},
  title        = {Online Adaptation of Visual Odometry Frontends with Image-Conditioned Reinforcement Learning},
  howpublished = {arXiv:2603.21785},
  year         = {2026},
  note         = {Preprint, sem revis{\~a}o por pares at{\'e} a data de acesso. Dispon{\'i}vel em: \url{https://arxiv.org/abs/2603.21785}. Acesso em: 17 dez. 2026}
}
% Página do arXiv (v2, 17 set. 2026): política de RL condicionada à imagem
% escolhe limiar do FAST, janela do KLT e limiar do RANSAC a cada passo;
% ATE médio até 8% menor e tempo até 57% menor que parâmetros fixos.

@article{gauglitz2011evaluation,
  author  = {Gauglitz, Steffen and H{\"o}llerer, Tobias and Turk, Matthew},
  title   = {Evaluation of Interest Point Detectors and Feature Descriptors for Visual Tracking},
  journal = {International Journal of Computer Vision},
  volume  = {94},
  number  = {3},
  pages   = {335--360},
  year    = {2011},
  doi     = {10.1007/s11263-011-0431-5}
}

@inproceedings{tareen2018comparative,
  author    = {Tareen, Shaharyar Ahmed Khan and Saleem, Zahra},
  title     = {A Comparative Analysis of {SIFT}, {SURF}, {KAZE}, {AKAZE}, {ORB}, and {BRISK}},
  booktitle = {Proceedings of the International Conference on Computing, Mathematics and Engineering Technologies (iCoMET)},
  pages     = {1--10},
  year      = {2018},
  doi       = {10.1109/ICOMET.2018.8346440}
}

@inproceedings{ferrarini2019visual,
  author    = {Ferrarini, Bruno and Waheed, Maria and Waheed, Sania and Ehsan, Shoaib and Milford, Michael and McDonald-Maier, Klaus D.},
  title     = {Visual Place Recognition for Aerial Robotics: Exploring Accuracy-Computation Trade-off for Local Image Descriptors},
  booktitle = {Proceedings of the NASA/ESA Conference on Adaptive Hardware and Systems (AHS)},
  pages     = {103--108},
  year      = {2019},
  doi       = {10.1109/AHS.2019.00011}
}
% Crossref + arXiv:1908.00258: compara descritores locais em imagens aéreas
% medindo precisão e custo; em hardware embarcado limitado, abrir mão de
% alguma precisão é inevitável.

% ---------------------------------------------------------------------------
% 3. Previsão de desempenho a partir da imagem; textura e frequência
% ---------------------------------------------------------------------------

@inproceedings{hartmann2014predicting,
  author    = {Hartmann, Wilfried and Havlena, Michal and Schindler, Konrad},
  title     = {Predicting Matchability},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {9--16},
  year      = {2014},
  doi       = {10.1109/CVPR.2014.9}
}

@article{haralick1973textural,
  author  = {Haralick, Robert M. and Shanmugam, K. and Dinstein, Its'hak},
  title   = {Textural Features for Image Classification},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics},
  volume  = {SMC-3},
  number  = {6},
  pages   = {610--621},
  year    = {1973},
  doi     = {10.1109/TSMC.1973.4309314}
}

@inproceedings{pechpacheco2000diatom,
  author    = {Pech-Pacheco, J. L. and Crist{\'o}bal, G. and Chamorro-Mart{\'i}nez, J. and Fern{\'a}ndez-Valdivia, J.},
  title     = {Diatom Autofocusing in Brightfield Microscopy: A Comparative Study},
  booktitle = {Proceedings of the 15th International Conference on Pattern Recognition (ICPR)},
  volume    = {3},
  pages     = {314--317},
  year      = {2000},
  doi       = {10.1109/ICPR.2000.903548}
}
% Crossref. Origem usual da "variância do Laplaciano" como medida de foco
% (atribuição conferida só pelos metadados; conferir no PDF a seção do operador).

@article{pertuz2013analysis,
  author  = {Pertuz, Said and Puig, Domenec and Garcia, Miguel Angel},
  title   = {Analysis of Focus Measure Operators for Shape-from-Focus},
  journal = {Pattern Recognition},
  volume  = {46},
  pages   = {1415--1432},
  year    = {2013},
  doi     = {10.1016/j.patcog.2012.11.011}
}
% Crossref (busca bibliográfica): volume 46, p. 1415-1432. O número (5) não
% veio no registro consultado; conferir antes de usar.

@article{vanderschaaf1996modelling,
  author  = {van der Schaaf, A. and van Hateren, J. H.},
  title   = {Modelling the Power Spectra of Natural Images: Statistics and Information},
  journal = {Vision Research},
  volume  = {36},
  number  = {17},
  pages   = {2759--2770},
  year    = {1996},
  doi     = {10.1016/0042-6989(96)00002-8}
}

@article{torralba2003statistics,
  author  = {Torralba, Antonio and Oliva, Aude},
  title   = {Statistics of Natural Image Categories},
  journal = {Network: Computation in Neural Systems},
  volume  = {14},
  number  = {3},
  pages   = {391--412},
  year    = {2003},
  doi     = {10.1088/0954-898X_14_3_302}
}

@inproceedings{shi1994good,
  author    = {Shi, Jianbo and Tomasi, Carlo},
  title     = {Good Features to Track},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {593--600},
  year      = {1994},
  doi       = {10.1109/CVPR.1994.323794}
}

@inproceedings{zhang2017active,
  author    = {Zhang, Zichao and Forster, Christian and Scaramuzza, Davide},
  title     = {Active Exposure Control for Robust Visual Odometry in {HDR} Environments},
  booktitle = {Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  pages     = {3894--3901},
  year      = {2017},
  doi       = {10.1109/ICRA.2017.7989449}
}

@article{mousavi2021using,
  author  = {Mousavi, Vahid and Varshosaz, Masood and Remondino, Fabio},
  title   = {Using Information Content to Select Keypoints for {UAV} Image Matching},
  journal = {Remote Sensing},
  volume  = {13},
  number  = {7},
  pages   = {1302},
  year    = {2021},
  doi     = {10.3390/rs13071302}
}
% Página da MDPI: entropia, saliência e coeficiente de textura para filtrar
% pontos de SIFT/SURF/MSER/BRISK em pares de imagens de VANT.

% ---------------------------------------------------------------------------
% 4. Introspecção / previsão de falha
% ---------------------------------------------------------------------------

@inproceedings{daftry2016introspective,
  author    = {Daftry, Shreyansh and Zeng, Sam and Bagnell, J. Andrew and Hebert, Martial},
  title     = {Introspective Perception: Learning to Predict Failures in Vision Systems},
  booktitle = {Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {1743--1750},
  year      = {2016},
  doi       = {10.1109/IROS.2016.7759279}
}
% Crossref + arXiv:1607.08665: prevê falha a partir da entrada bruta do
% sensor; demonstrado em voo autônomo de micro-VANT.

@article{gurau2018learn,
  author  = {Gur{\u{a}}u, Corina and Rao, Dushyant and Tong, Chi Hay and Posner, Ingmar},
  title   = {Learn from Experience: Probabilistic Prediction of Perception Performance to Avoid Failure},
  journal = {The International Journal of Robotics Research},
  volume  = {37},
  number  = {9},
  pages   = {981--995},
  year    = {2018},
  doi     = {10.1177/0278364917730603}
}
% Crossref (impresso 2018; online em out. 2017).

@inproceedings{rabiee2021ivslam,
  author    = {Rabiee, Sadegh and Biswas, Joydeep},
  title     = {{IV-SLAM}: Introspective Vision for Simultaneous Localization and Mapping},
  booktitle = {Proceedings of the 2020 Conference on Robot Learning (CoRL)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {155},
  pages     = {1100--1109},
  year      = {2021},
  note      = {Preprint em arXiv:2008.02760}
}
% PMLR v155 (rabiee21a) e arXiv:2008.02760: modelo de ruído das features
% dependente do contexto da imagem, aprendido de forma autossupervisionada.

% ---------------------------------------------------------------------------
% 5. Ensembles e mistura de especialistas
% ---------------------------------------------------------------------------

@article{jacobs1991adaptive,
  author  = {Jacobs, Robert A. and Jordan, Michael I. and Nowlan, Steven J. and Hinton, Geoffrey E.},
  title   = {Adaptive Mixtures of Local Experts},
  journal = {Neural Computation},
  volume  = {3},
  number  = {1},
  pages   = {79--87},
  year    = {1991},
  doi     = {10.1162/neco.1991.3.1.79}
}

@article{yuksel2012twenty,
  author  = {Yuksel, Seniha Esen and Wilson, Joseph N. and Gader, Paul D.},
  title   = {Twenty Years of Mixture of Experts},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  volume  = {23},
  number  = {8},
  pages   = {1177--1193},
  year    = {2012},
  doi     = {10.1109/TNNLS.2012.2200299}
}

@inproceedings{dietterich2000ensemble,
  author    = {Dietterich, Thomas G.},
  title     = {Ensemble Methods in Machine Learning},
  booktitle = {Multiple Classifier Systems (MCS 2000)},
  series    = {Lecture Notes in Computer Science},
  volume    = {1857},
  pages     = {1--15},
  publisher = {Springer},
  address   = {Berlin, Heidelberg},
  year      = {2000},
  doi       = {10.1007/3-540-45014-9_1}
}
% Crossref (container: LNCS / Multiple Classifier Systems). O volume 1857 é o
% do LNCS deste MCS; não veio no registro do Crossref, conferir.

% ---------------------------------------------------------------------------
% 6. Classificadores tabulares, importância e validação
% ---------------------------------------------------------------------------

@article{breiman2001random,
  author  = {Breiman, Leo},
  title   = {Random Forests},
  journal = {Machine Learning},
  volume  = {45},
  number  = {1},
  pages   = {5--32},
  year    = {2001},
  doi     = {10.1023/A:1010933404324}
}

@article{friedman2001greedy,
  author  = {Friedman, Jerome H.},
  title   = {Greedy Function Approximation: A Gradient Boosting Machine},
  journal = {The Annals of Statistics},
  volume  = {29},
  number  = {5},
  pages   = {1189--1232},
  year    = {2001},
  doi     = {10.1214/aos/1013203451}
}

@inproceedings{chen2016xgboost,
  author    = {Chen, Tianqi and Guestrin, Carlos},
  title     = {{XGBoost}: A Scalable Tree Boosting System},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {785--794},
  year      = {2016},
  doi       = {10.1145/2939672.2939785}
}

@article{roberts2017cross,
  author  = {Roberts, David R. and Bahn, Volker and Ciuti, Simone and Boyce, Mark S. and Elith, Jane and
             Guillera-Arroita, Gurutzeta and Hauenstein, Severin and Lahoz-Monfort, Jos{\'e} J. and
             Schr{\"o}der, Boris and Thuiller, Wilfried and Warton, David I. and Wintle, Brendan A. and
             Hartig, Florian and Dormann, Carsten F.},
  title   = {Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure},
  journal = {Ecography},
  volume  = {40},
  number  = {8},
  pages   = {913--929},
  year    = {2017},
  doi     = {10.1111/ecog.02881}
}
% Crossref (resumo): "We recommend that block cross-validation be used
% wherever dependence structures exist in a dataset".

@article{strobl2007bias,
  author  = {Strobl, Carolin and Boulesteix, Anne-Laure and Zeileis, Achim and Hothorn, Torsten},
  title   = {Bias in Random Forest Variable Importance Measures: Illustrations, Sources and a Solution},
  journal = {BMC Bioinformatics},
  volume  = {8},
  pages   = {25},
  year    = {2007},
  doi     = {10.1186/1471-2105-8-25}
}

@article{fisher2019all,
  author  = {Fisher, Aaron and Rudin, Cynthia and Dominici, Francesca},
  title   = {All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously},
  journal = {Journal of Machine Learning Research},
  volume  = {20},
  number  = {177},
  pages   = {1--81},
  year    = {2019}
}
% Página do JMLR (jmlr.org/papers/v20/18-760.html). Sem DOI.

@inproceedings{grinsztajn2022why,
  author    = {Grinsztajn, L{\'e}o and Oyallon, Edouard and Varoquaux, Ga{\"e}l},
  title     = {Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?},
  booktitle = {Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track},
  year      = {2022},
  doi       = {10.52202/068431-0037},
  note      = {Preprint em arXiv:2207.08815}
}
% Página dos anais do NeurIPS (papers.nips.cc). Páginas não listadas ali.

% ---------------------------------------------------------------------------
% 7. Seleção sensível a custo / cascatas / embarcados
% ---------------------------------------------------------------------------

@inproceedings{viola2001rapid,
  author    = {Viola, Paul and Jones, Michael},
  title     = {Rapid Object Detection Using a Boosted Cascade of Simple Features},
  booktitle = {Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)},
  volume    = {1},
  pages     = {I-511--I-518},
  year      = {2001},
  doi       = {10.1109/CVPR.2001.990517}
}

@inproceedings{bolukbasi2017adaptive,
  author    = {Bolukbasi, Tolga and Wang, Joseph and Dekel, Ofer and Saligrama, Venkatesh},
  title     = {Adaptive Neural Networks for Efficient Inference},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70},
  pages     = {527--536},
  year      = {2017}
}
% Página do PMLR (v70/bolukbasi17a). Preprint arXiv:1702.07811.

@inproceedings{taylor2018adaptive,
  author    = {Taylor, Ben and Sanz Marco, Vicent and Wolff, Willy and Elkhatib, Yehia and Wang, Zheng},
  title     = {Adaptive Deep Learning Model Selection on Embedded Systems},
  booktitle = {Proceedings of the 19th ACM SIGPLAN/SIGBED International Conference on Languages, Compilers, and Tools for Embedded Systems (LCTES)},
  pages     = {31--43},
  year      = {2018},
  doi       = {10.1145/3211332.3211336}
}
% Crossref + arXiv:1805.04252: modelo preditivo treinado offline escolhe, por
% entrada, qual rede rodar num Jetson TX2; +7,52% de acurácia e 1,8x menos
% tempo frente à rede mais capaz usada sozinha.
```
