#!/bin/bash
# Two-node single-instruction ld/st latency test.
#
# node1 owns the host memory. node2 borrows it as a remote NUMA node and
# issues the timed loads and stores. ld on node2 reads data whose home is node1.
#
# Usage:
#   node2$ ./obmm_ubmem_ldst.sh setup
#   node2$ ./obmm_ubmem_ldst.sh measure <numa-id>
#
# Optional local baseline on node2:
#   node2$ ./obmm_ubmem_ldst.sh local
#
# node1 does not issue the timed ld/st. Keep the export alive while node2 runs.

set -euo pipefail

dir=$(cd "$(dirname "$0")" && pwd)
bin="$dir/obmm_ubmem_ldst"
src="$dir/obmm_ubmem_ldst.c"
name=${NAME:-cpu_ldst}
size=${SIZE:-128M}

build()
{
	if [[ ! -x "$bin" || "$src" -nt "$bin" ]]; then
		gcc -O2 -o "$bin" "$src" -ldl
	fi
}

need_node2_tools()
{
	if [[ $(uname -m) != aarch64 ]]; then
		echo "run the measurement on the aarch64 node2" >&2
		exit 1
	fi
}

cmd=${1:-}
case "$cmd" in
setup)
	if ! command -v ubsectl >/dev/null; then
		echo "ubsectl is not in PATH" >&2
		exit 1
	fi
	echo "creating NUMA borrow of node1 host memory: name=$name size=$size"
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
	need_node2_tools
	build
	echo "== node2 CPU UB.Mem ld/st to node1 memory, numa-id=$numa_id =="
	"$bin" cpu "$numa_id"
	echo
	echo "== node2 GPU ld/st to the same node1 memory, numa-id=$numa_id =="
	"$bin" gpu "$numa_id"
	;;
local)
	need_node2_tools
	build
	echo "== node2 CPU ld/st to local memory =="
	"$bin" cpu local
	echo
	echo "== node2 GPU ld/st to local host memory =="
	"$bin" gpu local
	;;
*)
	cat <<EOF
usage:
  $0 setup              # run on node2, borrows node1 host memory
  $0 measure <numa-id>  # run on node2, times one ld/st
  $0 local              # run on node2, local baseline

node1 only lends the memory. Timed ld/st is issued on node2.
A single instruction measures 4B, 8B, and 16B.
32B..1KB, 264B, and 656B are rejected because they need more than one ld/st.
EOF
	exit 1
	;;
esac
