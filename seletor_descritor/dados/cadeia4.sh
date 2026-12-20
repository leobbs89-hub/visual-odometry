cd /c/Users/bbs_l/MESTRADO_REPOS/CODIGOS/visual-odometry-seletor/seletor_descritor
until grep -q "CADEIA2 FIM" dados/cadeia2.log; do sleep 15; done
../../visual-odometry/.venv/Scripts/python.exe -u scripts/campanha_cenas_novas.py 2>&1
echo "COMPARACAO $(date)"; ../../visual-odometry/.venv/Scripts/python.exe scripts/comparar_rotas.py > dados/comparacao_rotas.txt 2>&1
echo "SELETOR $(date)"; .venv-ml/Scripts/python.exe -u scripts/avaliar_cenas_novas.py --ofat > dados/novas_ofat.txt 2>&1
echo "CADEIA4 FIM rc=$? $(date)"
