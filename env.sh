# Source me (frontend or job): explicit paths, no reliance on ~/.bashrc
# (login shells and PBS jobs on brno2 don't read ~/.bashrc).
export WD=/storage/plzen1/home/kasnezde
export PROJ=$WD/projects/finetuning
export WD_CACHE_DIR=$WD/.cache
export WD_VIRTUALENV_DIR=$WD/virtualenv
export UV=$WD/.local/bin/uv
export UV_CACHE_DIR=$WD_CACHE_DIR/uv
export PIP_CACHE_DIR=$WD_CACHE_DIR/pip
export HF_HOME=$WD_CACHE_DIR/huggingface
export HF_HUB_CACHE=$HF_HOME/hub          # override site default (points to node scratch)
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_XET_HIGH_PERFORMANCE=1
export VENV_TRAIN=$WD_VIRTUALENV_DIR/finetuning       # unsloth + trl + peft
export VENV_VLLM=$WD_VIRTUALENV_DIR/finetuning-vllm   # vllm (inference, eval)
export BASE_MODEL=openeurollm/prelude-base
export PATH=$WD/.local/bin:$PATH
export UV_PYTHON_INSTALL_DIR=$WD/.local/share/uv/python   # keep uv-managed pythons on brno2 (default = node's site home)
export VLLM_USE_FLASHINFER_SAMPLER=0                       # flashinfer JIT sampling kernel fails to link on sm_120 (grogu)
export FLASHINFER_WORKSPACE_BASE=${SCRATCHDIR:-$WD_CACHE_DIR}   # JIT cache off the node home
