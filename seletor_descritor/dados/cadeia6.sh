cd /c/Users/bbs_l/MESTRADO_REPOS/CODIGOS/visual-odometry-seletor/seletor_descritor; P=../../visual-odometry/.venv/Scripts/python.exe; L=/c/Users/bbs_l/MESTRADO_REPOS/_ferramentas_ge/gravar_resto.log
until grep -q "SEGUIR FIM" $L; do sleep 10; done
$P -W ignore scripts/conferir_gravacoes.py 2>/dev/null | tee dados/conferencia.txt
n=$(grep -cE "^[0-9]+ " dados/conferencia.txt); if ! grep -q "problemas: \[\]" dados/conferencia.txt || [ "$n" != 51 ]; then echo "GRAVACOES COM PROBLEMA ($n de 51)"; echo "CADEIA6 FIM"; exit 1; fi
$P -u scripts/campanha_real.py 2>&1; echo "COMPARACAO $(date)"; $P scripts/comparar_rotas.py > dados/comparacao_rotas.txt 2>&1
echo "SELETOR $(date)"; .venv-ml/Scripts/python.exe -u scripts/avaliar_cenas_novas.py --real > dados/novas_real.txt 2>&1; echo "CADEIA6 FIM rc=$? $(date)"
