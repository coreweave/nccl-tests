#!/usr/bin/env bash
# GPU-free tests for the reporter. A mock endpoint validates every row against the columnar
# results API rules. Run via `make test`.
set -uo pipefail
cd "$(dirname "$0")/.."
BUILD=${BUILDDIR:-build}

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

PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "ok    $*"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL  $*"; }
check() { local d=$1; shift; if eval "$@"; then ok "$d"; else fail "$d"; fi; }

npaths() { if [[ -f $WORK/m.paths ]]; then wc -l < "$WORK/m.paths"; else echo 0; fi; }
validation() { cat "$WORK/m.validation" 2>/dev/null || echo "NONE"; }

echo "# foundation: helpers, row rules, JSON and one PUT"
check "foundation: unit checks pass"            '"$BUILD/foundation_test" "http://127.0.0.1:$PORT/v2/runs/unit/results"'
check "foundation: the PUT arrived once"        '[[ $(npaths) -eq 1 ]]'
check "foundation: rows pass the API rules"     '[[ $(validation) == PASS ]]'
check "mock: accepts and rejects at the limits" 'python3 test/mock_limits.py "$PORT"'

echo
echo "# http: a failed libcurl setup step sends nothing and leaves nothing allocated"
check "http: a normal PUT sends once"           '"$BUILD/http_setup_test" ok'
check "http: failed library init"               '"$BUILD/http_setup_test" init'
check "http: failed method option"              '"$BUILD/http_setup_test" method'
check "http: failed auth header"                '"$BUILD/http_setup_test" header'

echo
echo "passed $PASS, failed $FAIL"
[[ $FAIL -eq 0 ]]
