#!/usr/bin/env bash
# Kör från ursprungliga llama.cpp/build/bin. Ingen installation och ingen ändring av HEAD.
set -euo pipefail
umask 077
fail() { echo "Avbryter. $*" >&2; exit 1; }
root=$(git rev-parse --show-toplevel)
old=$root/build/bin/llama-server
[[ -x $old && -r $root/build/CMakeCache.txt ]] || fail "Kontrollera ursprungligt repo och build/bin."
[[ $(git -C "$root" rev-parse HEAD) == c47b51df1921e6ae554492f97b79733f7207250a ]] || fail "Annan referenscommit än v9.1."
jobs=${JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "Ogiltigt JOBS."
folder=$root-v10s-cache-match-gen-thin
log=$folder/build_v10s_checkpoint_thinning_4090.log
fork=https://github.com/FredrikAV/llama.cpp
branch=claude/v10s-checkpoint-thinning
base=786dc78b83bb66d69dc927458763d3e20db746c8 # PR 33774, samma som build_v10s_4090.sh
fix=e4a91bbd2b5298db8432676d8ee42bdd706f5742 # gallringen från PR 36375
fetch() {
    git -C "$root" fetch --no-tags "$fork" "refs/heads/$branch"
    sha=$(git -C "$root" rev-parse --verify 'FETCH_HEAD^{commit}')
    git -C "$root" merge-base --is-ancestor "$base" "$sha" || fail "Grenen bygger inte på $base."
    git -C "$root" merge-base --is-ancestor "$fix" "$sha" || fail "Grenen saknar $fix."
}
if [[ ! -e $folder ]]; then
    fetch
    git -C "$root" worktree add --detach "$folder" "$sha"
    echo "$sha" > "$folder/.v10s-commit"
fi
[[ -f $folder/.v10s-commit ]] || fail "Mappen finns men saknar versionsfil."
sha=$(cat "$folder/.v10s-commit")
[[ $(git -C "$folder" rev-parse HEAD) == "$sha" ]] || fail "Ändrad PR-commit."
git -C "$folder" diff --quiet HEAD -- || fail "Ändrade spårade filer i PR-katalogen."
for exe in /proc/[0-9]*/exe; do
    [[ $(readlink "$exe" 2>/dev/null || true) != "$folder/build/bin/llama-server"* ]] || fail "Stoppa servern som körs från $folder först."
done
# Finns nya commits på grenen flyttas katalogen till dem och binären byggs om.
have=$sha
fetch
if [[ $sha != "$have" ]]; then
    git -C "$root" merge-base --is-ancestor "$have" "$sha" || fail "Grenen bygger inte vidare på $have."
    git -C "$folder" checkout --quiet --detach "$sha"
    echo "$sha" > "$folder/.v10s-commit"
    echo "Uppdaterad $have till $sha"
fi
cd "$folder"
exec > >(tee "$log") 2>&1
echo "Gren $branch $sha"
echo "Bas PR 33774 $base"
echo "Byggkatalog $folder/build"
sha256sum "$old"
/usr/local/cuda/bin/nvcc --version
unset LD_PRELOAD
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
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
ldd ./llama-server > ../v10s-cache-match-gen-thin-ldd.txt
cat ../v10s-cache-match-gen-thin-ldd.txt
if grep -q 'not found' ../v10s-cache-match-gen-thin-ldd.txt; then fail "Bibliotek saknas."; fi
awk -v dir="$PWD/" '$1 ~ /^lib(ggml|llama|mtmd)/ && $2=="=>" && index($3,dir)!=1 {print "Fel bibliotek",$0; err=1} END{exit err}' ../v10s-cache-match-gen-thin-ldd.txt
./llama-server --version
./llama-server --help > ../v10s-cache-match-gen-thin-help.txt 2>&1
for flag in --checkpoint-gen-max --checkpoint-gen-step --cache-match-text --kv-offload-sparse --cache-type-idx --moe-cache-mib --moe-cache-cpu-share --load-mode --lazy-mode; do
    grep -F -- "$flag" ../v10s-cache-match-gen-thin-help.txt || fail "Saknar $flag"
done
sha256sum "$old" ./llama-server
echo "Byggkontroll OK. Ingen modell laddades."
echo "Server $PWD/llama-server"
echo "Logg $log"
