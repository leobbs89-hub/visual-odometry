cd /c/Users/bbs_l/MESTRADO_REPOS/CODIGOS; P=visual-odometry/.venv/Scripts/python.exe; S=visual-odometry-seletor/seletor_descritor
while tasklist //FI "PID eq 29820" //NH | grep -q 29820 || tasklist //FI "PID eq 30492" //NH | grep -q 30492; do sleep 5; done
echo "pip torch $(date +%T)"; $P -m pip install -q --force-reinstall --no-deps torch==2.8.0+cu126 torchvision==0.23.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126 || exit 1
echo "pip resto $(date +%T)"; $P -m pip install -q -r $S/dados/requisitos_venv_pipeline.txt && $P -m pip install -q -e visual-odometry/LightGlue --no-deps || exit 2
$P -m pip check; $P -c "import torch,cv2,numpy;print(torch.__version__,torch.cuda.is_available(),cv2.__version__,numpy.__version__)" || exit 3
echo "teste $(date +%T)"; $P -u $S/scripts/testar_ambiente.py || { echo "ERRO ambiente"; exit 4; }
echo "cenas $(date +%T)"; $P -u $S/scripts/rodar_cenas_novas.py; echo "CADEIA FIM $? $(date +%T)"
