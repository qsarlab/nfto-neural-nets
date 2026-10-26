# Make the pip-installed NVIDIA libraries visible to TensorFlow.
#
# TensorFlow 2.21 finds most of the nvidia-* wheels on its own but not cuSOLVER,
# and then silently falls back to the CPU ("Cannot dlopen some GPU libraries").
# Source this after activating the U-Net environment on machines without a
# system-wide CUDA installation:
#
#   . .venv-unet/bin/activate
#   source envs/cuda_libs.sh
_nvidia_libs="$(python -c 'import glob, os, nvidia; print(":".join(sorted(glob.glob(os.path.join(list(nvidia.__path__)[0], "*", "lib")))))' 2>/dev/null)"
if [ -n "$_nvidia_libs" ]; then
    export LD_LIBRARY_PATH="${_nvidia_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    echo "cuda_libs.sh: no nvidia-* packages in the active environment; nothing to do" >&2
fi
unset _nvidia_libs
