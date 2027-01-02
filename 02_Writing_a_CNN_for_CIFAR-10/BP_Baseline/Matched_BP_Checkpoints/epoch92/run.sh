set -eu
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python_bin="${WSP_PYTHON:-python3}"
data="${WSP_CIFAR_DATA:-$PWD/../../../../Shared_Data/cifar-10-batches-py}"
output="${WSP_REPLAY_OUTPUT:-output}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
selected=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)
test -n "$selected"
test ! -e "$output/checkpoints"
mkdir -p "$output"
WSP_CHECK_DATA="$data/" awk 'substr($0,67,5)=="data/" { $0=substr($0,1,66) ENVIRON["WSP_CHECK_DATA"] substr($0,72) } {print}' inputs.sha256 | sha256sum -c -
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,driver_version,memory.free,utilization.gpu --format=csv > "$output"/gpu.csv
cat "$output"/gpu.csv
"$python_bin" -m pip check
"$python_bin" - <<'PY'
import sys,torch
sys.path.insert(0, "code")
import train_cifar10_bp as t
torch.manual_seed(t.SEED)
m=t.read_network(t.INFERENCE).Cifar10CNN()
assert torch.cuda.device_count() == 1
print("PyTorch",torch.__version__, "CUDA",torch.version.cuda, "GPU", torch.cuda.get_device_name(0))
print("Initial tensor hash", t.tensor_hash(m))
assert t.tensor_hash(m) == '7669cf866ebf06c654e8ce080c936c2a4e202f08fa2f10588c8f6bca6adebb5b'
assert torch.__version__.split('+')[0]=='2.9.1' and torch.version.cuda=='12.8'
PY
"$python_bin" -u code/train_cifar10_bp.py --data "$data" --output "$output/checkpoints" --gpu 0
test -s "$output"/checkpoints/results.json
sha256sum "$output"/checkpoints/epoch_092.pt "$output"/checkpoints/resume_092.pt
echo RELOAD_VERIFIED
