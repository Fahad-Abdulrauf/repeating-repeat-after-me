#!/usr/bin/env bash
#SBATCH --job-name=transformer-env
#SBATCH --cpus-per-task=12
#SBATCH --mem=16GB
#SBATCH --time=02:00:00

set -euo pipefail
source "$SLURM_SUBMIT_DIR/hpc/config.sh"

singularity exec --overlay "$OVERLAY":rw "$SIF" /bin/bash <<'SETUP'
set -euo pipefail
if [[ ! -x /ext3/miniforge3/bin/python ]]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p /ext3/miniforge3
fi

source /ext3/miniforge3/etc/profile.d/conda.sh
if ! conda env list | awk '$1 == "copy" { found=1 } END { exit !found }'; then
  conda create -y -n copy python=3.11
fi
conda activate copy
echo 'torch==2.5.1' > /ext3/torch-constraints.txt
export PIP_CONSTRAINT=/ext3/torch-constraints.txt
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy transformers==4.46.3 pytest tqdm

cat > /ext3/env.sh <<'ENV'
#!/usr/bin/env bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate copy
ENV
chmod +x /ext3/env.sh
python -c 'import torch, transformers, pytest; print(torch.__version__, transformers.__version__)'
SETUP
