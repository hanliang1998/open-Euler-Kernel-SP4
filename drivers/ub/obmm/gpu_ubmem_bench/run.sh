#!/bin/bash
# GPU access to cacheable host DRAM borrowed from node1.
#
# node1 owns the memory. node2 borrows it as a NUMA node. The timed loads
# and stores are issued by the GPU on node2.
#
# Usage:
#   node2$ ./run.sh setup
#   node2$ ./run.sh measure <numa-id>
#   node2$ ./run.sh local
#
# Keep the export alive while node2 runs. The mapping must be the cacheable
# NUMA borrow, not the noncacheable share mapping.

set -euo pipefail

dir=$(cd "$(dirname "$0")" && pwd)
bin="$dir/gpu_ubmem_bench"
name=${NAME:-gpu_ubmem}
size=${SIZE:-128M}

build()
{
	make -C "$dir"
}

cmd=${1:-}
case "$cmd" in
setup)
	if ! command -v ubsectl >/dev/null; then
		echo "ubsectl is not in PATH" >&2
		exit 1
	fi
	echo "creating cacheable NUMA borrow of node1 host memory: name=$name size=$size"
	ubsectl create memory -t numa -s "$size" -n "$name"
	echo
	echo "note the printed numa-id, then run:"
	echo "  $0 measure <numa-id>"
	;;
measure)
	numa_id=${2:-}
	if [[ -z "$numa_id" ]]; then
		echo "usage: $0 measure <numa-id>" >&2
		exit 1
	fi
	build
	echo "== GPU CC access to borrowed node1 DRAM, numa-id=$numa_id =="
	"$bin" all "$numa_id"
	;;
local)
	build
	echo "== GPU access to local node2 DRAM =="
	"$bin" all local
	;;
*)
	echo "usage: $0 setup | measure <numa-id> | local" >&2
	exit 1
	;;
esac
