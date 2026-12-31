#!/bin/bash
# Build NVIDIA nvbandwidth on node2 without CMake.
# The system cmake links libuv and aborts in uv_spawn on this machine.
#
# Usage, after the sources are in /home/netlab/nvbandwidth:
#   ./build_nvbandwidth.sh
#
# The build applies nvbandwidth_host_numa.patch. With it, NVBW_HOST_NUMA=<node>
# puts the host test buffers on that NUMA node, for example memory borrowed
# from node1. Without the variable, nvbandwidth tests local memory as before.
#
# It then applies nvbandwidth_flush_cache.patch. NVBW_FLUSH_CACHE=once flushes
# the CPU cache after the latency test writes its pointer chain.
# NVBW_FLUSH_CACHE=each also flushes before every timed GPU run.
#
# Optional overrides:
#   NVBW_DIR=/home/netlab/nvbandwidth
#   ARGPARSE_DIR=/home/netlab/argparse-3.2
#   CUDA_HOME=/usr/local/cuda-13.5
#   CUDA_ARCH=80

set -euo pipefail

NVBW_DIR=${NVBW_DIR:-/home/netlab/nvbandwidth}
ARGPARSE_DIR=${ARGPARSE_DIR:-/home/netlab/argparse-3.2}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.5}
CUDA_ARCH=${CUDA_ARCH:-80}
ARGPARSE_URL=https://github.com/p-ranav/argparse/archive/refs/tags/v3.2.tar.gz

PATCH_DIR=$(cd "$(dirname "$0")" && pwd)

export PATH="$CUDA_HOME/bin:$PATH"

if [[ ! -f "$NVBW_DIR/nvbandwidth.cpp" ]]; then
	echo "nvbandwidth sources not found in $NVBW_DIR" >&2
	exit 1
fi
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
	echo "nvcc not found at $CUDA_HOME/bin/nvcc" >&2
	exit 1
fi
if ! command -v g++ >/dev/null; then
	echo "g++ is not in PATH" >&2
	exit 1
fi

if [[ ! -f "$ARGPARSE_DIR/include/argparse/argparse.hpp" ]]; then
	echo "downloading argparse v3.2"
	tmpdir=$(mktemp -d)
	curl -k -L -o "$tmpdir/argparse-3.2.tar.gz" "$ARGPARSE_URL"
	tar xf "$tmpdir/argparse-3.2.tar.gz" -C "$(dirname "$ARGPARSE_DIR")"
	rm -rf "$tmpdir"
fi
if [[ ! -f "$ARGPARSE_DIR/include/argparse/argparse.hpp" ]]; then
	echo "argparse header not found in $ARGPARSE_DIR" >&2
	exit 1
fi

# Usage: apply_patch <patch file> <header that its change to memcpy.cpp includes>
apply_patch()
{
	local file=$PATCH_DIR/$1
	local header=$2
	local apply check

	if grep -q "$header" "$NVBW_DIR/memcpy.cpp"; then
		echo "$1 already applied"
		return 0
	fi
	echo "applying $1"
	if command -v patch >/dev/null; then
		apply=(patch -p1 --forward --batch -i "$file")
		check=("${apply[@]}" --dry-run)
	else
		apply=(git apply "$file")
		check=(git apply --check "$file")
	fi
	# Check first so a mismatch leaves the sources untouched.
	if ! (cd "$NVBW_DIR" && "${check[@]}" && "${apply[@]}"); then
		echo "$1 does not match the sources in $NVBW_DIR (made for v1.0.0)" >&2
		exit 1
	fi
}

apply_patch nvbandwidth_host_numa.patch host_numa.h
apply_patch nvbandwidth_flush_cache.patch cpu_cache.h

probe()
{
	local name=$1
	local src=$2
	local file
	file=$(mktemp /tmp/nvbw-probe-XXXXXX.cpp)
	printf '%s\n' "$src" > "$file"
	if g++ -I"$CUDA_HOME/include" -c "$file" -o "$file.o" >/dev/null 2>&1; then
		echo "-D$name"
	fi
	rm -f "$file" "$file.o"
}

find_libcuda()
{
	local candidate
	for candidate in \
		/usr/lib64/libcuda.so.1 \
		/usr/lib64/libcuda.so \
		/lib64/libcuda.so.1 \
		"$CUDA_HOME/lib64/libcuda.so" \
		"$CUDA_HOME/lib64/stubs/libcuda.so"; do
		if [[ -e "$candidate" ]]; then
			echo "$candidate"
			return 0
		fi
	done
	return 1
}

lib_has_symbol()
{
	local lib=$1
	local symbol=$2
	nm -D "$lib" 2>/dev/null | grep -q "[[:space:]]${symbol}$"
}

LIBCUDA=$(find_libcuda) || {
	echo "libcuda.so not found" >&2
	exit 1
}
echo "using libcuda: $LIBCUDA"

defs=()
# Headers in CUDA 13.5 declare these APIs, but the installed driver library
# may not export them. Enable the feature only when both sides agree.
if lib_has_symbol "$LIBCUDA" cuLogicalEndpointCreate; then
	defs+=($(probe NVBW_HAVE_LE_API '#include <cuda.h>
void test() { CUlogicalEndpointProp p = {}; (void)p; }
int main() { return 0; }'))
	defs+=($(probe NVBW_HAVE_LE_DEVICE_ATTRS '#include <cuda.h>
int main() {
    auto a = CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED;
    auto b = CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES;
    (void)a; (void)b;
    return 0;
}'))
else
	echo "libcuda does not export cuLogicalEndpointCreate; LE tests disabled"
fi
if lib_has_symbol "$LIBCUDA" cuFabricCpyBatchAsync; then
	defs+=($(probe NVBW_HAVE_FABRIC_CPY_API '#include <cuda.h>
int main() {
    CUDA_FABRIC_COPY_BATCH_OP op = {};
    (void)cuFabricCpyBatchAsync;
    (void)op;
    return 0;
}'))
else
	echo "libcuda does not export cuFabricCpyBatchAsync; fabric copy tests disabled"
fi
defs+=($(probe NVBW_HAVE_UGPU_MEMORY_NODE_SPLIT '#include <cuda.h>
int main() {
    CUmemAllocationProp p = {};
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    (void)p;
    return 0;
}'))
defs+=($(probe NVBW_HAVE_NVML_CONF_COMPUTE_SETTINGS '#include <nvml.h>
int main() {
    nvmlSystemConfComputeSettings_v1_t settings = {};
    settings.version = nvmlSystemConfComputeSettings_v1;
    (void)settings;
    auto x = NVML_CC_SYSTEM_FEATURE_ENABLED;
    auto y = NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE;
    (void)x; (void)y;
    return 0;
}'))

echo "feature flags: ${defs[*]:-none}"

cat > "$NVBW_DIR/nvbandwidth_version.h" <<'EOF'
#ifndef NVBANDWIDTH_VERSION_H_
#define NVBANDWIDTH_VERSION_H_
#define NVBANDWIDTH_VERSION_MAJOR 1
#define NVBANDWIDTH_VERSION_MINOR 0
#define NVBANDWIDTH_VERSION_PATCH 0
#define NVBANDWIDTH_VERSION "v1.0.0"
#define GIT_VERSION "manual"
#endif
EOF

inc=(
	-I"$NVBW_DIR"
	-I"$NVBW_DIR/json"
	-I"$ARGPARSE_DIR/include"
	-I"$CUDA_HOME/include"
)

cd "$NVBW_DIR"
rm -f ./*.o nvbandwidth

cpp_files=(
	cuda_version_check
	environment
	testcase
	testcases
	memcpy
	nvbandwidth
	multinode_memcpy
	multinode_testcases
	output
	json_output
	perf_parser_output
)
for f in "${cpp_files[@]}"; do
	echo "g++ $f.cpp"
	g++ -std=c++17 -O2 "${inc[@]}" "${defs[@]}" -c "$f.cpp" -o "$f.o"
done
echo "g++ json/jsoncpp.cpp"
g++ -std=c++17 -O2 "${inc[@]}" -c json/jsoncpp.cpp -o jsoncpp.o

echo "nvcc kernels.cu"
nvcc -std=c++17 -O2 -arch="sm_${CUDA_ARCH}" "${inc[@]}" "${defs[@]}" -c kernels.cu -o kernels.o
echo "nvcc kernels_multimem.cu"
nvcc -std=c++17 -O2 -arch="sm_${CUDA_ARCH}" "${inc[@]}" "${defs[@]}" -c kernels_multimem.cu -o kernels_multimem.o
echo "nvcc kernels_le_tma_stub.cu"
nvcc -std=c++17 -O2 -arch="sm_${CUDA_ARCH}" "${inc[@]}" "${defs[@]}" -c kernels_le_tma_stub.cu -o kernels_le_tma_stub.o

echo "link nvbandwidth"
g++ -o nvbandwidth ./*.o \
	-L"$CUDA_HOME/lib64" -L/usr/lib64 \
	-lcudart -lcuda -lnvidia-ml -ldl \
	-Wl,-rpath,"$CUDA_HOME/lib64"

echo "built $NVBW_DIR/nvbandwidth"
"$NVBW_DIR/nvbandwidth" --version
echo
echo "run:"
echo "  $NVBW_DIR/nvbandwidth -t host_device_latency_sm"
echo "  $NVBW_DIR/nvbandwidth -t host_to_device_memcpy_sm device_to_host_memcpy_sm device_local_copy"
echo "remote memory on NUMA node 5:"
echo "  NVBW_HOST_NUMA=5 $NVBW_DIR/nvbandwidth -t host_device_latency_sm"
echo "  NVBW_FLUSH_CACHE=once NVBW_HOST_NUMA=5 $NVBW_DIR/nvbandwidth -t host_device_latency_sm"
echo "  NVBW_FLUSH_CACHE=each NVBW_HOST_NUMA=5 $NVBW_DIR/nvbandwidth -t host_device_latency_sm"
echo "  NVBW_HOST_NUMA=5 $NVBW_DIR/nvbandwidth -b 64 -t host_to_device_memcpy_sm device_to_host_memcpy_sm"
