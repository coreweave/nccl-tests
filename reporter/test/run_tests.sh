#!/usr/bin/env bash
# GPU-free tests for the reporter. A fake nccl-tests binary, test/fake_run.cc, drives the
# hooks exactly as all_reduce_perf would, and a mock endpoint validates every row against
# the columnar results API rules. Run via `make test`.
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=build/fake_run
[[ -x $BIN ]] || { echo "build first: make build/fake_run"; exit 2; }

WORK=$(mktemp -d)
MOCK=0
trap '[[ $MOCK -gt 0 ]] && kill $MOCK 2>/dev/null; rm -rf "$WORK"' EXIT
PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
python3 test/mock_endpoint.py "$PORT" "$WORK/m" &
MOCK=$!
for _ in $(seq 50); do
  python3 -c "import socket;socket.create_connection(('127.0.0.1',$PORT),0.2)" 2>/dev/null && break
  sleep 0.1
done
URL="http://127.0.0.1:$PORT/v2/runs/{run_id}/results"

PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "ok    $*"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL  $*"; }
check() { local d=$1; shift; if eval "$@"; then ok "$d"; else fail "$d"; fi; }

# run NAME [VAR=value ...] runs the fake with a clean reporter environment plus the given variables.
RC=0; ELAPSED=0
run() {
  local name=$1; shift
  local t0; t0=$(date +%s.%N)
  # Scrub ambient reporter settings, every variable under a recorded prefix and the Slurm job
  # id so row counts do not depend on the surrounding environment. Container images set NCCL_*.
  local -a scrub=(); local v
  for v in $(env | grep -oE '^((NCCL|UCX|UCC|HCOLL|SHARP|OMPI|OPAL|PRTE|PMIX|PMI|MPICH|I_MPI|CUDA|GDRCOPY|MLX5|RDMAV|IBV)_[A-Za-z0-9_]*|SLURM_JOB_ID)=' | tr -d '='); do scrub+=(-u "$v"); done
  env "${scrub[@]}" NCCL_TESTS_REPORT_URL_FILE=/nonexistent NCCL_TESTS_REPORT_NAMESPACE_FILE=/nonexistent "$@" \
      "$BIN" all_reduce_perf -b 8 -e 1G -g 4 ${EXTRA_ARGS:-} >"$WORK/$name.out" 2>"$WORK/$name.err"
  RC=$?
  ELAPSED=$(python3 -c "import time; print(time.time()-$t0)")
}
npaths() { if [[ -f $WORK/m.paths ]]; then wc -l < "$WORK/m.paths"; else echo 0; fi; }
validation() { cat "$WORK/m.validation" 2>/dev/null || echo "NONE"; }
rows() { python3 test/rows.py "$WORK/m.body" "$@"; }
reset_mock() { rm -f "$WORK"/m.*; }
nartifacts() { if [[ -f $WORK/m.artifacts ]]; then wc -l < "$WORK/m.artifacts"; else echo 0; fi; }
results_run_id() { sed -n 's|^/v2/runs/\([^/]*\)/results$|\1|p' "$WORK/m.paths" 2>/dev/null | head -1; }

echo "# inactive: no endpoint provisioned"
run t1
check "inactive: exit code passes through"      '[[ $RC -eq 0 ]]'
check "inactive: no request made"               '[[ $(npaths) -eq 0 ]]'
check "inactive: stderr empty"                  '[[ ! -s $WORK/t1.err ]]'
check "inactive: stdout is the test banner"     'grep -q "Collective test concluded" $WORK/t1.out'

echo "# active: delivery and row content"
reset_mock
run t2 NCCL_TESTS_REPORT_URL="$URL" NCCL_DEBUG=INFO NCCL_IB_HCA=mlx5_0 NCCL_VERSION=2.30.4-1 \
       NCCL_COMM_ID=10.0.0.1:1234 NCCL_TOPO_FILE=/home/user/topo.xml NCCL_MY_SECRET=x \
       NCCL_API_TOKEN=t NCCL_IB_PKEY=0x8001 UCX_TLS=rc_x,cuda_copy UCX_IB_PKEY=0x8002 \
       OMPI_MCA_pml=ucx OMPI_MCA_extra="Bearer abc" UCX_EXTRA_HF=hf_abc123 CUDA_EXTRA_PEM="-----BEGIN KEY" SLURM_JOB_USER=alice MY_VAR=1 \
       NCCL_TESTS_REPORT_TAG_SKU=gb300 NCCL_TESTS_REPORT_IMAGE=img:1 NCCL_TESTS_REPORT_NAMESPACE=team-a SLURM_JOB_ID=42
check "active: exactly one request"             '[[ $(npaths) -eq 1 ]]'
check "active: rows pass the API rules"         '[[ $(validation) == PASS ]]'
check "active: run id is a UUIDv7 in the path"  'grep -Eq "^/v2/runs/[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}/results$" $WORK/m.paths'
check "active: stdout identical to inactive"    'cmp -s $WORK/t1.out $WORK/t2.out'
check "active: stderr empty"                    '[[ ! -s $WORK/t2.err ]]'
check "metric rows: 10 sizes x 7 + 4 run rows"  '[[ $(rows count nccl-test-metric) -eq 74 ]]'
check "in-place: bus and algorithm bandwidth and latency" '[[ $(rows count nccl-test-metric bandwidth_in_place) -eq 10 && $(rows count nccl-test-metric alg_bandwidth_in_place) -eq 10 && $(rows count nccl-test-metric latency_in_place) -eq 10 ]]'
check "out-of-place: algorithm bandwidth"        '[[ $(rows count nccl-test-metric alg_bandwidth) -eq 10 ]]'
check "out_of_bounds row from the footer"        '[[ $(rows value nccl-test-metric out_of_bounds) == 0.0 || $(rows value nccl-test-metric out_of_bounds) == 0 ]]'
check "no min_bandwidth_check row without -a"    '[[ $(rows count nccl-test-metric min_bandwidth_check) -eq 0 ]]'
check "no cycle key on a single cycle"           '[[ "$(rows ctx nccl-test-metric latency cycle message_size=4K)" == None ]]'
check "config rows: 12 recorded variables + 12 settings + argv" '[[ $(rows count_except_source nccl-test-config library) -eq 25 ]]'
check "library: kernel and OS release recorded"  '[[ -n "$(rows value nccl-test-config kernel_release)" && $(rows ctx nccl-test-config kernel_release source) == library ]]'
check "library: OS release recorded"             '[[ -n "$(rows value nccl-test-config os_release)" ]]'
check "library: at least one library row" '[[ $(rows count_source nccl-test-config library) -ge 1 ]]'
check "facts: vbios, gpu numa node and cpu placement per GPU" '[[ $(rows ctx nccl-test-node-facts gpu vbios gpu=0) == 97.00.D0.00.5B && $(rows ctx nccl-test-node-facts gpu cpu_affinity gpu=2) == 72-143 && $(rows ctx nccl-test-node-facts gpu cpu_numa_nodes gpu=2) == 1 ]]'
check "facts: gpu numa node recorded"            '[[ "$(rows ctx nccl-test-node-facts gpu gpu_numa_node gpu=3)" == 1 || "$(rows ctx nccl-test-node-facts gpu gpu_numa_node gpu=3)" == 1.0 ]]'
check "facts: unknown vbios left out"            '[[ "$(rows ctx nccl-test-node-facts gpu vbios gpu=1)" == None ]]'
check "facts: library versions for each node"    '[[ $(rows count_source nccl-test-node-facts library) -ge 2 && -n "$(rows value nccl-test-node-facts kernel_release node=fakehost-02)" ]]'
check "facts rows: one per GPU"                 '[[ $(rows count nccl-test-node-facts gpu) -eq 4 ]]'
check "mean bandwidth row carries the footer"   '[[ $(rows value nccl-test-metric bandwidth agg=mean) == 150.25 ]]'
check "verdict PASS on a clean run"             '[[ $(rows ctx nccl-test-metric bandwidth verdict agg=mean) == PASS ]]'
check "returncode row is 0"                     '[[ $(rows value nccl-test-metric returncode) == 0 ]]'
check "per-size bandwidth is the oop bus_bw"    '[[ $(rows value nccl-test-metric bandwidth agg=sample message_size=8) == 100 ]]'
check "message_size humanized (4K)"             '[[ $(rows value nccl-test-metric latency message_size=4K) == 21.5 ]]'
check "tag_* from NCCL_TESTS_REPORT_TAG_*"      '[[ $(rows ctx nccl-test-metric returncode tag_sku) == gb300 ]]'
check "image, job_id carried"                   '[[ $(rows ctx nccl-test-metric returncode image) == img:1 && $(rows ctx nccl-test-metric returncode job_id) == 42 ]]'
check "namespace carried on the configured-URL path" '[[ $(rows ctx nccl-test-metric returncode namespace) == team-a ]]'
check "nccl_version is the loaded library, not NCCL_VERSION" '[[ $(rows ctx nccl-test-metric returncode nccl_version) == 2.31.2 && $(rows ctx nccl-test-metric returncode nccl_library_version) == 2.31.2 && $(rows value nccl-test-config NCCL_VERSION) == 2.30.4-1 ]]'
check "headers and cuda versions dotted"        '[[ $(rows ctx nccl-test-metric returncode nccl_headers_version) == 2.21.4 && $(rows ctx nccl-test-metric returncode cuda_version) == 12.4 ]]'
check "test_name from the program name"         '[[ $(rows ctx nccl-test-metric returncode test_name) == all_reduce_perf ]]'
check "run uuid from the footer"                '[[ $(rows ctx nccl-test-metric returncode uuid) == 11111111-2222-4333-8444-555555555555 ]]'
check "config: NCCL_DEBUG from environment"     '[[ $(rows value nccl-test-config NCCL_DEBUG) == INFO && $(rows ctx nccl-test-config NCCL_DEBUG source) == environment ]]'
check "config: reporter's own variables excluded" '! rows names nccl-test-config | grep -q NCCL_TESTS_REPORT'
check "config: NCCL_IB_HCA recorded"            '[[ $(rows value nccl-test-config NCCL_IB_HCA) == mlx5_0 ]]'
check "config: every set NCCL_* recorded"       '[[ $(rows value nccl-test-config NCCL_COMM_ID) == 10.0.0.1:1234 && $(rows value nccl-test-config NCCL_TOPO_FILE) == /home/user/topo.xml ]]'
check "config: UCX and MPI settings recorded"   '[[ $(rows value nccl-test-config UCX_TLS) == rc_x,cuda_copy && $(rows value nccl-test-config OMPI_MCA_pml) == ucx ]]'
check "config: credential-shaped names dropped" '! rows names nccl-test-config | grep -q -E "NCCL_MY_SECRET|NCCL_API_TOKEN"'
check "config: partition keys kept despite KEY" '[[ $(rows value nccl-test-config NCCL_IB_PKEY) == 0x8001 && $(rows value nccl-test-config UCX_IB_PKEY) == 0x8002 ]]'
check "config: credential-shaped values redacted" '[[ "$(rows value nccl-test-config OMPI_MCA_extra)" == "<redacted>" ]]'
check "config: fork value prefixes also redacted" '[[ "$(rows value nccl-test-config UCX_EXTRA_HF)" == "<redacted>" && "$(rows value nccl-test-config CUDA_EXTRA_PEM)" == "<redacted>" ]]'
check "config: other prefixes not recorded"     '! rows names nccl-test-config | grep -q -E "SLURM_JOB_USER|MY_VAR"'
check "config: step_factor, not step_bytes"     '[[ $(rows value nccl-test-config step_factor) == 2 ]] && ! rows names nccl-test-config | grep -q step_bytes'
check "config: argv recorded"                   '[[ "$(rows value nccl-test-config argv)" == *"all_reduce_perf -b 8 -e 1G -g 4"* ]]'
check "facts: serial when no uuid"              '[[ $(rows value nccl-test-node-facts gpu gpu=1) == 1650123456789 ]]'
check "facts: PCI bus id when neither"          '[[ $(rows value nccl-test-node-facts gpu gpu=2) == 0000:1d:00 ]]'
check "facts: uuid when known"                  '[[ $(rows value nccl-test-node-facts gpu gpu=0) == GPU-663051f8-43a9-e63c-6886-da4b882cd700 ]]'
check "facts: uuid wins over a shared serial"   '[[ $(rows value nccl-test-node-facts gpu gpu=3) == GPU-663051f8-43a9-e63c-6886-da4b882cd703 && $(rows ctx nccl-test-node-facts gpu serial gpu=3) == 1650123456789 ]]'
check "facts: no uuid context when unknown"     '[[ $(rows ctx nccl-test-node-facts gpu uuid gpu=1) == None ]]'
check "facts: device node wins, name trimmed"   '[[ $(rows ctx nccl-test-node-facts gpu node gpu=0) == fakehost-01 && "$(rows ctx nccl-test-node-facts gpu device_name gpu=0)" == "NVIDIA GB300" ]]'

echo "# only the writer rank sends"
reset_mock
run t3 NCCL_TESTS_REPORT_URL="$URL" FAKE_WRITER=0
check "non-writer: no request"                  '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'

echo "# unreachable endpoint"
run t4 NCCL_TESTS_REPORT_URL="http://127.0.0.1:9/x" NCCL_TESTS_REPORT_CONNECT_TIMEOUT=1 NCCL_TESTS_REPORT_MAX_TIME=2
check "unreachable: exit code unchanged"        '[[ $RC -eq 0 ]]'
check "unreachable: silent"                     '[[ ! -s $WORK/t4.err ]]'
check "unreachable: bounded delay (<3 s)"       'python3 -c "import sys; sys.exit(0 if $ELAPSED < 3 else 1)"'

echo "# failing test"
reset_mock
run t5 NCCL_TESTS_REPORT_URL="$URL" FAKE_RC=7 FAKE_ERR="NCCL error: unhandled system error"
check "failing: exit code 7 passes through"     '[[ $RC -eq 7 ]]'
check "failing: verdict FAIL, returncode 7"     '[[ $(rows ctx nccl-test-metric returncode verdict) == FAIL && $(rows value nccl-test-metric returncode) == 7 ]]'
check "failing: error_message config row"       '[[ $(rows count nccl-test-config error_message) -eq 1 ]]'

echo "# wrong elements"
reset_mock
run t6 NCCL_TESTS_REPORT_URL="$URL" FAKE_WRONG=1
check "wrong_elements summed per size"          '[[ $(rows value nccl-test-metric wrong_elements message_size=64) == 3 ]]'

echo "# client-side limits"
reset_mock
BIG=$(head -c 40000 /dev/zero | tr '\0' a)
TAGS=(); for i in $(seq 70); do TAGS+=("NCCL_TESTS_REPORT_TAG_T$(printf %03d "$i")=v"); done
run t7 NCCL_TESTS_REPORT_URL="$URL" "NCCL_TESTS_REPORT_TAG_BIG=$BIG" "NCCL_TESTS_REPORT_TAG_Weird-Name=x" "NCCL_IB_HCA=$BIG$BIG" "${TAGS[@]}"
check "limits: fake ran and one request arrived" '[[ $RC -eq 0 && $(npaths) -eq 1 ]]'
check "limits: rows still pass the API rules"   '[[ $(validation) == PASS ]]'
check "limits: strings clipped to 32 KiB"       'x=$(rows maxstr) && [[ $x -le 32768 ]]'
check "limits: at most 64 context keys"         'x=$(rows maxkeys) && [[ $x -le 64 ]]'

echo "# switches"
reset_mock
run t8 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT=0
check "NCCL_TESTS_REPORT=0 disables"            '[[ $(npaths) -eq 0 ]]'
run t9 NCCL_TESTS_REPORT_URL=""
check "empty URL disables"                      '[[ $(npaths) -eq 0 ]]'
echo "$URL" > "$WORK/url"
run t10 NCCL_TESTS_REPORT_URL_FILE="$WORK/url"
check "URL from a mounted file"                 '[[ $(npaths) -eq 1 ]]'
reset_mock
run t11 NCCL_TESTS_REPORT_URL="$URL"; run t12 NCCL_TESTS_REPORT_URL="$URL"
check "two runs get two distinct run ids"       '[[ $(npaths) -eq 2 && $(sort -u $WORK/m.paths | wc -l) -eq 2 ]]'
reset_mock
run t13 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_RUN_ID=my-run-1
check "run id override in the path"             '[[ $(cat $WORK/m.paths) == /v2/runs/my-run-1/results ]]'
reset_mock
run t14 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_DEBUG=1 NCCL_TESTS_REPORT_AUTH_HEADER="X-Test: secret"
check "debug: logs to stderr"                   'grep -q "\[nccl-tests-ext\] delivered" $WORK/t14.err'
check "debug: stdout still identical"           'cmp -s $WORK/t1.out $WORK/t14.out'
check "auth header forwarded"                   'grep -q "auth=secret" $WORK/m.meta'

echo "# default-on: detection by resolving a collector host, only inside a cluster"
printf 'nameserver 10.0.0.10
search team-a.svc.cluster.local svc.cluster.local cluster.local
' > "$WORK/resolv.k8s"
printf 'nameserver 192.168.1.1
search home.lan
' > "$WORK/resolv.laptop"
printf 'nameserver 10.0.0.10
search verify-b.svc.cluster.local svc.cluster.local cluster.local
' > "$WORK/resolv.skip"
reset_mock
run d1 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: in a cluster, host resolves, request sent"   '[[ $RC -eq 0 && $(npaths) -eq 1 ]]'
check "default-on: default path and run id used"                'grep -Eq "^/v2/runs/[0-9a-f-]{36}/results$" $WORK/m.paths'
check "default-on: rows pass the API rules"                      '[[ $(validation) == PASS ]]'
check "default-on: stdout still identical"                       'cmp -s $WORK/t1.out $WORK/d1.out'
reset_mock
run d2 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="no-such-host.invalid,127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: first candidate fails, second resolves"       '[[ $(npaths) -eq 1 ]]'
reset_mock
run d3 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.laptop" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: outside a cluster, no request"                '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'
run d4 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="no-such-host.invalid" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: no candidate resolves, no request, exit unchanged" '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'
check "default-on: unresolved lookup stays quick (<5 s)"         'python3 -c "import sys; sys.exit(0 if $ELAPSED < 5 else 1)"'
printf 'nameserver 10.0.0.10
search team-a.devcluster.local cluster.local.example.com
' > "$WORK/resolv.lookalike"
reset_mock
run d3b NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.lookalike" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: a look-alike search domain is not a cluster" '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'
printf 'nameserver 10.0.0.10
search cluster.local.
' > "$WORK/resolv.dot"
reset_mock
run d3c NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.dot" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "default-on: cluster.local with a trailing dot is a cluster" '[[ $(npaths) -eq 1 ]]'
reset_mock
run d5 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s"
check "default-on: no candidate hosts configured, no request"    '[[ $(npaths) -eq 0 ]]'
echo "# skip list"
run d6 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_TESTS_REPORT_NAMESPACE="verify-a" NCCL_TESTS_REPORT_SKIP_NAMESPACES="verify-a,verify-b"
check "skip list: namespace from env is skipped"                 '[[ $(npaths) -eq 0 ]]'
run d7 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.skip" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_TESTS_REPORT_SKIP_NAMESPACES="verify-a,verify-b"
check "skip list: namespace from resolv.conf search domain is skipped" '[[ $(npaths) -eq 0 ]]'
run d8 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.skip" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_TESTS_REPORT_SKIP_NAMESPACES="verify-a,verify-b" NCCL_TESTS_REPORT=1
check "skip list: NCCL_TESTS_REPORT=1 overrides the skip"        '[[ $(npaths) -eq 1 ]]'
reset_mock
run d9 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.laptop" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_TESTS_REPORT=1
check "forced: NCCL_TESTS_REPORT=1 reports outside a cluster"    '[[ $(npaths) -eq 1 ]]'
run d10 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_TESTS_REPORT_DEBUG=1
check "debug: reason and resolved endpoint logged"               'grep -q "in a cluster, endpoint resolved at finalize" $WORK/d10.err && grep -q "endpoint http://127.0.0.1:$PORT/v2/runs/" $WORK/d10.err'
run d11 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.laptop" NCCL_TESTS_REPORT_DEBUG=1
check "debug: inactive reason logged"                            'grep -q "inactive, no endpoint configured and no candidate hosts" $WORK/d11.err'

echo "# review fixes"
reset_mock
run e1 NCCL_TESTS_REPORT_URL="" NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT"
check "opt-out: empty NCCL_TESTS_REPORT_URL beats candidate hosts" '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'
reset_mock
run e2 NCCL_TESTS_REPORT_URL="$URL" FAKE_NSIZES=5000
check "cap: more than 4096 result lines sends nothing, exit unchanged" '[[ $(npaths) -eq 0 && $RC -eq 0 ]]'
reset_mock
run e3 NCCL_TESTS_REPORT_URL="$URL" FAKE_CPUTIME=1
check "cpu time: no latency rows under -C 1"     '[[ $(npaths) -eq 1 && $(rows count nccl-test-metric latency) -eq 0 && $(rows count nccl-test-metric latency_in_place) -eq 0 ]]'
check "cpu time: sent as cpu_time instead"       '[[ $(rows count nccl-test-metric cpu_time) -eq 10 && $(rows count nccl-test-metric cpu_time_in_place) -eq 10 ]]'
check "cpu time: bandwidth rows still present"   '[[ $(rows count nccl-test-metric bandwidth) -eq 11 ]]'
reset_mock
run e5 NCCL_TESTS_REPORT_URL="$URL" FAKE_CYCLES=3 FAKE_CHECK=120.5 FAKE_OOB=2
check "cycles: run-level cycles row"             '[[ $(rows value nccl-test-metric cycles) == 3.0 || $(rows value nccl-test-metric cycles) == 3 ]]'
check "cycles: rows tagged with their cycle"     '[[ "$(rows ctx nccl-test-metric latency cycle message_size=4K cycle=2)" == 2 || "$(rows ctx nccl-test-metric latency cycle message_size=4K cycle=2.0)" == 2.0 ]]'
check "footer: min_bandwidth_check and out_of_bounds" '[[ $(rows value nccl-test-metric min_bandwidth_check) == 120.5 && ( $(rows value nccl-test-metric out_of_bounds) == 2 || $(rows value nccl-test-metric out_of_bounds) == 2.0 ) ]]'
reset_mock
run e6 NCCL_TESTS_REPORT_URL="$URL" FAKE_TYPES=2
check "types: a sweep per type is not a cycle"   '[[ $(rows count nccl-test-metric cycles) -eq 0 && "$(rows ctx nccl-test-metric latency cycle message_size=4K dtype=half)" == None ]]'
reset_mock
run e7 NCCL_TESTS_REPORT_URL="$URL" FAKE_TYPES=2 FAKE_CYCLES=2
check "types: cycles counted within each type"   '[[ ( $(rows value nccl-test-metric cycles) == 2 || $(rows value nccl-test-metric cycles) == 2.0 ) && "$(rows ctx nccl-test-metric latency cycle message_size=4K dtype=half cycle=1)" == 1* ]]'
reset_mock
# -b 8 -e 16 -i 1 with float rounds each requested size down to whole elements.
ROUNDED=(FAKE_SIZES=8,8,8,8,12,12,12,12,16 FAKE_MIN=8 FAKE_MAX=16 FAKE_STEP=1 FAKE_FACTOR=1)
run e8 NCCL_TESTS_REPORT_URL="$URL" "${ROUNDED[@]}"
check "cycles: repeated rounded sizes are one cycle" '[[ $(rows count nccl-test-metric cycles) -eq 0 && $(rows count nccl-test-metric latency) -eq 9 ]]'
reset_mock
run e9 NCCL_TESTS_REPORT_URL="$URL" "${ROUNDED[@]}" FAKE_CYCLES=2
check "cycles: rounded sizes counted from run_config" '[[ ( $(rows value nccl-test-metric cycles) == 2 || $(rows value nccl-test-metric cycles) == 2.0 ) && "$(rows ctx nccl-test-metric latency cycle message_size=8 cycle=1)" == 1* ]]'
reset_mock
run e10 NCCL_TESTS_REPORT_URL="$URL" FAKE_SIZES=64 FAKE_MIN=64 FAKE_MAX=64 FAKE_STEP=1 FAKE_FACTOR=1 FAKE_CYCLES=3
check "cycles: a single size repeated is one cycle per line" '[[ $(rows value nccl-test-metric cycles) == 3* ]]'
reset_mock
run e11 NCCL_TESTS_REPORT_URL="$URL" FAKE_WRITER=0 FAKE_SHARED_RUN_ID=x FAKE_PAYLOAD_OUT="$WORK/libs.payload"
check "libraries: every process sends its versions at process_end, without log upload" 'grep -q "^L node=" "$WORK/libs.payload" && grep -q "kernel_release=" "$WORK/libs.payload"'
printf '\nL node=fakehost-02.example&libsharp_coll=libsharp_coll.so.5.2.0' > "$WORK/peer-libs.payload"
reset_mock
run e12 NCCL_TESTS_REPORT_URL="$URL" FAKE_PEER_PAYLOAD="$WORK/peer-libs.payload"
check "libraries: a peer's process_end versions reach its node facts" '[[ $(rows value nccl-test-node-facts libsharp_coll node=fakehost-02) == libsharp_coll.so.5.2.0 ]] && ! rows value nccl-test-node-facts libsharp_coll node=fakehost-01 >/dev/null 2>&1'
check "libraries: node facts still carry the pre-init versions" '[[ -n "$(rows value nccl-test-node-facts kernel_release node=fakehost-02)" ]]'
reset_mock
run e4 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_MAX_TIME=0 NCCL_TESTS_REPORT_CONNECT_TIMEOUT=0
check "timeouts: zero falls back to the defaults and still sends" '[[ $(npaths) -eq 1 ]]'

echo "# log upload"
AURL="http://127.0.0.1:$PORT/v1/runs/{run_id}/artifacts/{file}"
SHORT=$(hostname | cut -d. -f1)
printf 'NCCL INFO fake debug line\n' > "$WORK/dbg.$SHORT.log"
printf '{"fake": true}\n' > "$WORK/out.json"
status_of() { python3 test/rows.py "$WORK/m.body" ctx nccl-test-config log_status "$1" 2>/dev/null; }
statuses() { python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(' '.join(sorted(x['value'] for x in r if x['name']=='log_status')))" "$WORK/m.body"; }
reset_mock
run l1 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "logs: off unless NCCL_TESTS_REPORT_LOGS=1"   '[[ $(nartifacts) -eq 0 && $(npaths) -eq 1 && $(rows count nccl-test-config log_status) -eq 0 ]]'
reset_mock
EXTRA_ARGS="-J $WORK/out.json" run l2 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "logs: debug file goes to the artifact endpoint" '[[ $RC -eq 0 && $(nartifacts) -eq 1 && $(npaths) -eq 1 ]]'
check "logs: the -J file is never uploaded"         '! grep -q "\.json$" "$WORK/m.artifacts"'
check "logs: artifact shares the results run id"    'id=$(results_run_id) && [[ -n $id ]] && grep -q "^/v1/runs/$id/artifacts/" "$WORK/m.artifacts"'
check "logs: debug file named by host and pid"      'grep -qE "/artifacts/nccl-debug-${SHORT//[^A-Za-z0-9_-]/_}-[0-9]+\.log$" "$WORK/m.artifacts"'
check "logs: debug file body is the file"           'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && cmp -s "$f" "$WORK/dbg.$SHORT.log"'
check "logs: results carry the status"              '[[ $(statuses) == delivered && $(rows ctx nccl-test-config log_status source) == logs ]]'
check "scrub: a clean log has zero redactions"     'r=$(rows ctx nccl-test-config log_status redactions) && [[ ${r%.0} == 0 ]]'
check "logs: stdout unchanged"                      'cmp -s "$WORK/l1.out" "$WORK/l2.out"'
cat > "$WORK/sec.$SHORT.log" <<'SECRETS'
NCCL INFO comm 0x5555 rank 0 nranks 8 cudaDev 0 nvmlDev 0 busId 18000 - Init COMPLETE
NCCL INFO NCCL_IB_PKEY=0x8001 kept as a setting
export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMIK7MDENGbPxRfiCYsecretAAAA
pushing with ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ab now
Authorization: Basic dXNlcjpodW50ZXIy
fetching https://bob:hunter2pass@example.com/data
key id AKIAIOSFODNN7SECRETX in use
./run --db-password="s3cret value" --size 8
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEAsecretkeymaterial
-----END RSA PRIVATE KEY-----
NCCL INFO task-runner sk-learn monkey 5 done
SECRETS
reset_mock
run l2s NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/sec.%h.log"
check "scrub: the log is still delivered"           '[[ $(nartifacts) -eq 1 && $(statuses) == delivered ]]'
check "scrub: no credential reaches the endpoint"   'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && ! grep -qE "wJalrXUtnFEMI|ghp_ABCDEF|dXNlcjpodW50ZXIy|hunter2pass|AKIAIOSFODNN7SECRETX|s3cret|secretkeymaterial" "$f"'
check "scrub: credentials are marked as redacted"   'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && grep -q "AWS_SECRET_ACCESS_KEY=<redacted>" "$f" && grep -q "https://bob:<redacted>@example.com/data" "$f" && grep -q "^<redacted private key>$" "$f"'
check "scrub: ordinary lines are unchanged"         'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && grep -qxF "NCCL INFO comm 0x5555 rank 0 nranks 8 cudaDev 0 nvmlDev 0 busId 18000 - Init COMPLETE" "$f" && grep -qxF "NCCL INFO NCCL_IB_PKEY=0x8001 kept as a setting" "$f" && grep -qxF "NCCL INFO task-runner sk-learn monkey 5 done" "$f"'
check "scrub: the count is in the status row"       'r=$(rows ctx nccl-test-config log_status redactions) && [[ ${r%.0} == 7 ]]'
# Values with a structure of their own inside a sensitive assignment: an escaped quote, a key
# block over several lines (bare, quoted, and with escaped newlines), and a scheme with a token.
cat > "$WORK/sec2.$SHORT.log" <<'SECRETS'
DB_PASSWORD="prefix\"still-secret-1" next1
TLS_PRIVATE_KEY=-----BEGIN RSA PRIVATE KEY-----
MIIEunquotedkeybody2
-----END RSA PRIVATE KEY-----
after the bare key
SIGNING_KEY="-----BEGIN EC PRIVATE KEY-----
MHcquotedkeybody3
-----END EC PRIVATE KEY-----"
after the quoted key
ESCAPED_KEY="-----BEGIN PRIVATE KEY-----\nMIIescapedkeybody4\n-----END PRIVATE KEY-----\n" next4
run --api-auth=Bearer opaque-token-5 next5
run --proxy-auth=Basic dXNlcjpwYXNzd29yZDY= next6
CLIENT_CERT_KEY=-----BEGIN CERTIFICATE-----
MIIcertbody7
-----END CERTIFICATE-----
note EMPTY_TOKEN= next8
DB_PASSWORD=correct horse battery staple9
export SMTP_PASSWORD=another spaced secret10
MULTI_SECRET="first line secret11
second line secret11" next11
NCCL INFO said PASS="unclosed and the line ends
NCCL INFO a plain line stays
SECRETS
cat > "$WORK/sec2.expected" <<'EXPECTED'
DB_PASSWORD=<redacted> next1
TLS_PRIVATE_KEY=<redacted>
after the bare key
SIGNING_KEY=<redacted>
after the quoted key
ESCAPED_KEY=<redacted> next4
run --api-auth=<redacted> next5
run --proxy-auth=<redacted> next6
CLIENT_CERT_KEY=<redacted>
note EMPTY_TOKEN= next8
DB_PASSWORD=<redacted>
export SMTP_PASSWORD=<redacted>
MULTI_SECRET=<redacted> next11
NCCL INFO said PASS=<redacted>
NCCL INFO a plain line stays
EXPECTED
reset_mock
run l2t NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/sec2.%h.log"
check "scrub: escaped quotes, key blocks and scheme tokens in assignments" 'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && cmp -s "$f" "$WORK/sec2.expected"'
check "scrub: no part of those values reaches the endpoint" 'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && ! grep -qE "still-secret|keybody|opaque-token|dXNlcjpwYXNzd29yZDY|certbody|horse|spaced|secret11|unclosed" "$f"'
check "scrub: one redaction per assignment"         'r=$(rows ctx nccl-test-config log_status redactions) && [[ ${r%.0} == 11 ]]'
# A long eyJ word without a dot is not a JWT. Many of them must not make the scan slow.
python3 -c "import sys;open(sys.argv[1],'w').write(('eyJ'+'A'*60+' ')*30000)" "$WORK/eyj.$SHORT.log"
reset_mock
run l2u NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/eyj.%h.log"
check "scrub: many dot-free eyJ words stay quick (<3 s) and unchanged" 'f=$(ls "$WORK"/m.artifact.nccl-debug-*.log) && cmp -s "$f" "$WORK/eyj.$SHORT.log" && python3 -c "import sys; sys.exit(0 if $ELAPSED < 3 else 1)"'
reset_mock
run l3 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "no artifact endpoint: only the results are sent" '[[ $RC -eq 0 && $(nartifacts) -eq 0 && $(npaths) -eq 1 ]]'
check "no artifact endpoint: result rows untouched"     '[[ $(validation) == PASS && $(rows count nccl-test-metric bandwidth) -eq 11 ]]'
check "no artifact endpoint: status says so"            '[[ $(statuses) == no_artifact_endpoint ]]'
check "no artifact endpoint: no log content in the results" '! grep -q "fake debug line" "$WORK/m.body"'
reset_mock
run l4 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="http://127.0.0.1:9/v1/runs/{run_id}/artifacts/{file}" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "failed upload: status failed, results still sent" '[[ $RC -eq 0 && $(npaths) -eq 1 && $(statuses) == failed ]]'
check "failed upload: no log content in the results"     '! grep -q "fake debug line" "$WORK/m.body"'
printf 'NCCL INFO peer node line\n' > "$WORK/peer.log"
reset_mock
run l5p NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/peer.log" FAKE_WRITER=0 FAKE_SHARED_RUN_ID=x FAKE_PAYLOAD_OUT="$WORK/peer.payload"
check "peer: a non-writer process uploads its own log"  '[[ $(nartifacts) -eq 1 && $(npaths) -eq 0 ]] && grep -q "^/v1/runs/x/artifacts/" "$WORK/m.artifacts"'
check "peer: hands rank 0 one line and no content"      '[[ $(wc -l < "$WORK/peer.payload") -le 1 ]] && ! grep -q "peer node line" "$WORK/peer.payload"'
reset_mock
run l5 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log" FAKE_PEER_PAYLOAD="$WORK/peer.payload"
check "peer: rank 0 records every process's status"     '[[ $(statuses) == "delivered delivered" && $(rows count nccl-test-config log_status) -eq 2 ]]'
reset_mock
run l6 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" FAKE_PEER_PAYLOAD="$WORK/peer.payload" NCCL_TESTS_REPORT_CAPTURE_OUTPUT=0
check "status: no NCCL_DEBUG_FILE and the output copy off" '[[ $(statuses) == "delivered no_debug_file" ]]'
# Output copy: with log upload on and no NCCL_DEBUG_FILE, each process sends a copy of its own
# stdout and stderr, and what the user sees does not change.
mkdir -p "$WORK/tmpc"
reset_mock
run c1 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_TESTS_REPORT_DEBUG=1 TMPDIR="$WORK/tmpc"
check "output copy: sent as nccl-output-<host>-<pid>.log" '[[ $RC -eq 0 && $(nartifacts) -eq 1 && $(statuses) == delivered ]] && grep -qE "/artifacts/nccl-output-${SHORT//[^A-Za-z0-9_-]/_}-[0-9]+\.log$" "$WORK/m.artifacts"'
check "output copy: holds the test's stdout"       'f=$(ls "$WORK"/m.artifact.nccl-output-*.log) && grep -q "^# Collective test starting: all_reduce_perf" "$f"'
check "output copy: holds stderr too"              'f=$(ls "$WORK"/m.artifact.nccl-output-*.log) && grep -q "nccl-tests-ext" "$f"'
check "output copy: stdout unchanged"              'cmp -s "$WORK/l1.out" "$WORK/c1.out"'
check "output copy: stderr still reaches stderr"   'grep -q "keeping a copy of stdout and stderr" "$WORK/c1.err"'
check "output copy: no temporary file left"        '[[ -z $(ls -A "$WORK/tmpc") ]]'
check "output copy: no log content in the results" '! grep -q "Collective test starting" "$WORK/m.body"'
reset_mock
run c2 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" NCCL_TESTS_REPORT_CAPTURE_OUTPUT=0
check "output copy: off with NCCL_TESTS_REPORT_CAPTURE_OUTPUT=0" '[[ $(nartifacts) -eq 0 && $(statuses) == no_debug_file && -z $(ls -A "$WORK/tmpc") ]]'
reset_mock
run c3 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc"
check "output copy: never without NCCL_TESTS_REPORT_LOGS=1" '[[ $(nartifacts) -eq 0 && -z $(ls -A "$WORK/tmpc") ]]'
reset_mock
run c4 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" FAKE_NO_END=1
check "output copy: sent at finalize without process_end" '[[ $RC -eq 0 && $(nartifacts) -eq 1 && -z $(ls -A "$WORK/tmpc") ]]'
reset_mock
run c5 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" PATH=/nonexistent
check "output copy: without tee the test still runs" '[[ $RC -eq 0 && $(npaths) -eq 1 && $(statuses) == no_debug_file ]] && cmp -s "$WORK/l1.out" "$WORK/c5.out"'
reset_mock
run c6 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" FAKE_CRASH=1
sleep 0.5  # tee drains the pipe after the crash
check "output copy: a crash still shows its last lines" '[[ $RC -ne 0 ]] && grep -q "fake last words before a crash" "$WORK/c6.out"'
rm -f "$WORK"/tmpc/*  # a crashed process cannot remove its copy
mkdir -p "$WORK/-dash"
reset_mock
( cd "$WORK" && BIN="$OLDPWD/build/fake_run" && run c7 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="-dash" )
check "output copy: a TMPDIR starting with - is a path, not an option" '[[ $(nartifacts) -eq 1 && $(statuses) == delivered && -z $(ls -A "$WORK/-dash") ]]'
reset_mock
env NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_TESTS_REPORT_DEBUG=1 TMPDIR="$WORK/tmpc" \
    "$BIN" all_reduce_perf -b 8 -e 1G -g 4 >"$WORK/c8.both" 2>&1
check "output copy: shared stdout and stderr keep their order" 'f=$(ls "$WORK"/m.artifact.nccl-output-*.log) && [[ -s $f ]] && python3 -c "import sys;c=open(sys.argv[1],\"rb\").read();b=open(sys.argv[2],\"rb\").read();sys.exit(0 if c in b and b\"nccl-tests-ext\" in c and b\"Collective test starting\" in c else 1)" "$f" "$WORK/c8.both"'
reset_mock
# Two separate opens of one file: each has its own offset, so the program's writes overwrite
# each other there. A copy through tee could not reproduce that, so none is kept.
env NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_TESTS_REPORT_DEBUG=1 TMPDIR="$WORK/tmpc" \
    "$BIN" all_reduce_perf -b 8 -e 1G -g 4 >"$WORK/c9.same" 2>"$WORK/c9.same"
RC=$?
check "output copy: separate opens of one file are not copied" '[[ $RC -eq 0 && $(nartifacts) -eq 0 && $(statuses) == no_debug_file && -z $(ls -A "$WORK/tmpc") ]]'
# A tee that passes the output through but exits nonzero, as on a full $TMPDIR, leaves a copy
# that cannot be trusted: it is not sent, and what the user sees is unchanged.
mkdir -p "$WORK/badtee"
printf '#!/bin/sh\ncat\nexit 1\n' > "$WORK/badtee/tee"
chmod +x "$WORK/badtee/tee"
reset_mock
run c10 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" PATH="$WORK/badtee:$PATH"
check "output copy: a tee that exits nonzero is copy_incomplete" '[[ $RC -eq 0 && $(nartifacts) -eq 0 && $(statuses) == copy_incomplete && -z $(ls -A "$WORK/tmpc") ]]'
check "output copy: a failed tee still passes stdout through" 'cmp -s "$WORK/l1.out" "$WORK/c10.out"'
# Under a file size limit the copy can reach the limit while the test is still printing. tee
# must survive that, or the test's next write would have no reader. The limit applies to the
# test and its tee only: stdout is a pipe to a cat outside it.
run c11ref NCCL_TESTS_REPORT_URL="$URL" FAKE_CHATTER=100
reset_mock
mkfifo "$WORK/c11.fifo"
cat "$WORK/c11.fifo" >"$WORK/c11.err" &
( ulimit -f 1; exec env NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" FAKE_CHATTER=100 \
    "$BIN" all_reduce_perf -b 8 -e 1G -g 4 2>"$WORK/c11.fifo" ) | cat >"$WORK/c11.out"
RC=${PIPESTATUS[0]}
wait $!
check "output copy: tee's own error message stays out of stderr" '[[ ! -s "$WORK/c11.err" ]]'
check "output copy: a file size limit leaves the test and its stdout whole" '[[ $RC -eq 0 ]] && cmp -s "$WORK/c11ref.out" "$WORK/c11.out"'
check "output copy: a copy cut by the file size limit is copy_incomplete" '[[ $(nartifacts) -eq 0 && $(statuses) == copy_incomplete && -z $(ls -A "$WORK/tmpc") ]]'
# A file that already has this PID in its name, left by a crashed process or made by a process
# with the same PID on another node that shares TMPDIR, must not turn the copy off.
reset_mock
env NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" BIN="$BIN" \
    bash -c ': > "$TMPDIR/nccl-tests-output-$$.log"; : > "$TMPDIR/nccl-tests-output-$$"; exec "$BIN" all_reduce_perf -b 8 -e 1G -g 4' >"$WORK/c12.out" 2>"$WORK/c12.err"
check "output copy: an existing file with the same PID does not stop the copy" '[[ $(nartifacts) -eq 1 && $(statuses) == delivered && $(ls -A "$WORK/tmpc" | wc -l) -eq 2 ]]'
rm -f "$WORK"/tmpc/*
# A tee that is still holding earlier output when the copy stops, as with a slow consumer.
# What the test prints afterwards must not reach the destination ahead of it.
mkdir -p "$WORK/slowtee"
printf '#!/bin/sh\nsleep 3\nexec cat\n' > "$WORK/slowtee/tee"
chmod +x "$WORK/slowtee/tee"
reset_mock
env NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" TMPDIR="$WORK/tmpc" PATH="$WORK/slowtee:$PATH" \
    "$BIN" all_reduce_perf -b 8 -e 1G -g 4 >"$WORK/c13.out" 2>&1
RC=$?
sleep 2  # the slow tee and the relay behind it finish after the test has exited
check "output copy: output after a tee that is still draining keeps its order" '[[ $RC -eq 0 ]] && cmp -s "$WORK/l1.out" "$WORK/c13.out"'
check "output copy: a tee still draining is copy_incomplete" '[[ $(nartifacts) -eq 0 && $(statuses) == copy_incomplete && -z $(ls -A "$WORK/tmpc") ]]'
reset_mock
run l7 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_DEBUG_FILE="$WORK/nope.%h.log"
check "status: a missing debug file"               '[[ $(statuses) == missing && $(nartifacts) -eq 0 ]]'
python3 -c "import sys;open(sys.argv[1],'w').write(''.join('line %06d '%i + 'x'*90 + '\n' for i in range(40000)))" "$WORK/big.log"
reset_mock
run l9 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/big.log" NCCL_TESTS_REPORT_LOG_MAX_MIB=1
check "over the limit: not sent, status over_limit"  '[[ $(nartifacts) -eq 0 && $(statuses) == over_limit && $(npaths) -eq 1 ]]'
check "over the limit: file size recorded"           'b=$(rows ctx nccl-test-config log_status bytes) && [[ ${b%.0} == $(stat -c %s "$WORK/big.log") ]]'
if [[ $(id -u) -ne 0 ]]; then
  cp "$WORK/dbg.$SHORT.log" "$WORK/locked.log"; chmod 000 "$WORK/locked.log"
  reset_mock
  run l9r NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/locked.log"
  check "status: an unreadable debug file"          '[[ $(statuses) == unreadable && $(nartifacts) -eq 0 ]]'
  chmod 600 "$WORK/locked.log"
fi
reset_mock
run l10 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_ARTIFACT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "logs: artifact host found in a cluster"      '[[ $(nartifacts) -eq 1 && $(statuses) == delivered ]]'
reset_mock
run l10b NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="no-such-host.invalid" NCCL_TESTS_REPORT_ARTIFACT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "logs: no results host resolves, no log is sent" '[[ $RC -eq 0 && $(nartifacts) -eq 0 && $(npaths) -eq 0 ]]'
reset_mock
run l10c NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_RESOLV_CONF="$WORK/resolv.k8s" NCCL_TESTS_REPORT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_ARTIFACT_HOSTS="127.0.0.1" NCCL_TESTS_REPORT_PORT="$PORT" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "logs: results host resolves, log and results sent" '[[ $(nartifacts) -eq 1 && $(npaths) -eq 1 && $(statuses) == delivered ]]'
printf 'pct\n' > "$WORK/pct%.log"
reset_mock
run l11 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/pct%%.log"
check "logs: %% in NCCL_DEBUG_FILE is a literal %"  '[[ $(nartifacts) -eq 1 ]]'
reset_mock
run l12 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log" FAKE_NO_END=1
check "older fork: the writer still uploads its own log" '[[ $(nartifacts) -eq 1 && $(statuses) == delivered ]]'
reset_mock
run l13 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_DEBUG_FILE="$WORK/dbg.%h.log" FAKE_WRITER=0 FAKE_NO_END=1
check "older fork: other ranks send nothing"        '[[ $(npaths) -eq 0 && $(nartifacts) -eq 0 ]]'
LONG_ID=run-$(printf 'x%.0s' $(seq 70))
reset_mock
run l14 NCCL_TESTS_REPORT_URL="$URL" NCCL_TESTS_REPORT_RUN_ID="$LONG_ID"
check "run id: an override longer than the exchange stays whole" '[[ $(results_run_id) == "$LONG_ID" ]]'
FIXED_URL="http://127.0.0.1:$PORT/v2/runs/fixed-run/results"
reset_mock
run l15 NCCL_TESTS_REPORT_URL="$FIXED_URL" NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "fixed results URL without a run id: log not sent" '[[ $(nartifacts) -eq 0 && $(statuses) == no_run_id && $(npaths) -eq 1 ]]'
reset_mock
run l16 NCCL_TESTS_REPORT_URL="$FIXED_URL" NCCL_TESTS_REPORT_RUN_ID=fixed-run NCCL_TESTS_REPORT_LOGS=1 NCCL_TESTS_REPORT_ARTIFACT_URL="$AURL" NCCL_DEBUG_FILE="$WORK/dbg.%h.log"
check "fixed results URL with its run id: artifact" '[[ $(nartifacts) -eq 1 ]] && grep -q "^/v1/runs/fixed-run/artifacts/" "$WORK/m.artifacts"'

echo
echo "passed $PASS, failed $FAIL"
[[ $FAIL -eq 0 ]]
