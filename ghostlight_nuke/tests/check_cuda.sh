#!/bin/zsh
# Compile src/gl_cuda.cu for NVIDIA GPUs on a machine without CUDA: device code to PTX (sm_70 .. sm_90) and the host code,
# with Homebrew LLVM and the stand-in headers in tests/cuda_check. A compile check only; tests/frame_test runs the same
# file on the CPU (-DGL_CUDA_EMU).
set -e -o pipefail
cd "${0:A:h}/.."
LC=${LLVM:-/opt/homebrew/opt/llvm}/bin/clang++
[[ -x $LC ]] || { echo "needs LLVM with the NVPTX target (brew install llvm)"; exit 1; }
O=$(mktemp -d)
for a in sm_70 sm_75 sm_80 sm_86 sm_89 sm_90; do
  $LC -x cuda --cuda-device-only --cuda-gpu-arch=$a -nocudainc -nocudalib -std=c++17 -O3 -Isrc -Itests/cuda_check -S src/gl_cuda.cu -o $O/k.ptx
  echo "$a: $(grep -c '\.entry' $O/k.ptx) kernels"
done
$LC -x cuda --cuda-host-only -nocudainc -nocudalib -std=c++17 -O2 -Isrc -Itests/cuda_check -c src/gl_cuda.cu -o $O/h.o
echo "host code: ok"
rm -rf $O
