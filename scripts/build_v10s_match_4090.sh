#!/usr/bin/env bash
# Bygger llama-server för RTX 4090 från den utcheckning som scriptet ligger i.
# Samma CMake-val som build_v10s_4090.sh. Ingen installation, och inga andra kataloger ändras.
# Valfritt: JOBS=4 NVCC=/usr/local/cuda/bin/nvcc
set -euo pipefail
umask 077
fail() { echo "Avbryter. $*" >&2; exit 1; }

base=786dc78b83bb66d69dc927458763d3e20db746c8 # PR 33774
jobs=${JOBS:-4}
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "Ogiltigt JOBS."
[[ -x $nvcc ]] || fail "Hittar inte nvcc: $nvcc. Ange sökvägen med NVCC."

cd "$(dirname "${BASH_SOURCE[0]}")"
folder=$(git rev-parse --show-toplevel)
cd "$folder"
sha=$(git rev-parse HEAD)
git merge-base --is-ancestor "$base" HEAD || fail "Utcheckningen bygger inte på $base."
git grep -q -e '--cache-match-text' HEAD -- common/arg.cpp || fail "Utcheckningen saknar --cache-match-text."
git diff --quiet HEAD -- || fail "Ändrade spårade filer i $folder."

mkdir -p build
log=$folder/build/build_v10s_match_4090.log
exec > >(tee "$log") 2>&1
echo "Bas PR 33774 $base"
echo "Commit $sha"
echo "Byggkatalog $folder/build"
"$nvcc" --version
unset LD_PRELOAD
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ "-DCMAKE_CUDA_COMPILER=$nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3' \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=ON -DGGML_CUDA_COMPRESSION_MODE=size \
  -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_CUDA_FORCE_MMQ=OFF \
  -DGGML_CUDA_NO_PEER_COPY=OFF -DGGML_CUDA_NO_VMM=OFF
cmake --build build --config Release --target llama-server --parallel "$jobs"

cd build/bin
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd ./llama-server > ../v10s-match-ldd.txt
cat ../v10s-match-ldd.txt
if grep -q 'not found' ../v10s-match-ldd.txt; then fail "Bibliotek saknas."; fi
awk -v dir="$PWD/" '$1 ~ /^lib(ggml|llama|mtmd)/ && $2=="=>" && index($3,dir)!=1 {print "Fel bibliotek",$0; err=1} END{exit err}' ../v10s-match-ldd.txt || fail "Bibliotek från fel katalog."
./llama-server --version
./llama-server --help > ../v10s-match-help.txt 2>&1
for flag in --cache-match-text --kv-offload-sparse --cache-type-idx --moe-cache-mib --moe-cache-cpu-share --load-mode --lazy-mode; do
    grep -F -- "$flag" ../v10s-match-help.txt || fail "Saknar $flag"
done
sha256sum ./llama-server
echo "Byggkontroll OK. Ingen modell laddades."
echo "Server $PWD/llama-server"
echo "Logg $log"
