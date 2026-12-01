#!/bin/bash
# Runs all dynamic tests.
#   usage: run_tests.sh <build dir> [work dir]
# The build dir is the one configured from tests/dynamic (it holds test_dynamic,
# test_ddynamic and distributed_mmio/mtxd_to_bmtxd).
set -u
B=$(cd "$1" && pwd) || exit 1
W=${2:-$(mktemp -d)}
mkdir -p "$W" && cd "$W" || exit 1
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
pass=0; fail=0
ok()  { pass=$((pass+1)); }
bad() { fail=$((fail+1)); echo "FAIL: $*"; }

echo "== Random files: every format, forward and back"
if "$B/test_dynamic" random 1 "$W" > random.log 2>&1; then ok; else bad "random (see $W/random.log)"; tail -20 random.log; fi

echo "== Converter round trip"
for f in pattern_general real_symmetric integer_general; do
  mkdir -p conv && cp "$f.mtxd" conv/ || continue
  "$B/distributed_mmio/mtxd_to_bmtxd" "conv/$f.mtxd" > /dev/null && mv "conv/$f.mtxd" "conv/$f.orig.mtxd" \
    && "$B/distributed_mmio/mtxd_to_bmtxd" "conv/$f.bmtxd" > /dev/null \
    && cmp -s "conv/$f.mtxd" "conv/$f.orig.mtxd" && ok || bad "round trip $f"
done

echo "== Invalid files are rejected"
H='%%MatrixMarket dynamic-matrix coordinate'
expect_fail() { # name, expected message part, file content
  printf '%b' "$3" > "$1"
  out=$("$B/test_dynamic" read "$1" 2>&1); rc=$?
  if [ $rc -ne 0 ] && grep -q -- "$2" <<<"$out"; then ok; else bad "$1: rc=$rc, expected '$2', got: $out"; fi
}
expect_ok() {
  printf '%b' "$2" > "$1"
  out=$("$B/test_dynamic" read "$1" 2>&1) && ok || bad "$1 should be valid: $out"
}
expect_fail del_t0.mtxd        "deletion of edge (1, 2) at timestamp 0"  "$H pattern general\n2 2 2\n1 2 +1 0\n1 2 -1 0\n"
expect_fail ins_existing.mtxd  "inserted at timestamp 3 while it already exists" "$H pattern general\n2 2 2\n1 2 +1 0\n1 2 +1 3\n"
expect_fail del_missing.mtxd   "deleted at timestamp 2 while it does not exist" "$H pattern general\n3 3 2\n1 1 +1 0\n2 3 -1 2\n"
expect_fail del_twice.mtxd     "deleted at timestamp 5 while it does not exist" "$H pattern general\n2 2 3\n1 2 +1 0\n1 2 -1 4\n1 2 -1 5\n"
expect_fail net_two.mtxd       "inserted at timestamp 1 while it already exists" "$H pattern general\n2 2 2\n1 1 +1 1\n1 1 +1 1\n"
expect_fail dup_t0.mtxd        "inserted at timestamp 0 while it already exists" "$H pattern general\n2 2 2\n1 1 +1 0\n1 1 +1 0\n"
expect_fail zero_val.mtxd      "value 0 is not allowed"   "$H real general\n2 2 1\n1 1 +1 0 0.0\n"
expect_fail bad_op.mtxd        "op must be +1 or -1"      "$H real general\n2 2 1\n1 1 2 0 1.0\n"
expect_fail many_fields.mtxd   "too many fields"          "$H pattern general\n2 2 1\n1 1 +1 0 7\n"
expect_fail no_value.mtxd      "missing value"            "$H real general\n2 2 1\n1 1 +1 0\n"
expect_fail big_time.mtxd      "does not fit in 32 bits"  "$H pattern general\n2 2 1\n1 1 +1 4294967296\n"
expect_fail neg_time.mtxd      "invalid timestamp"        "$H pattern general\n2 2 1\n1 1 +1 -3\n"
expect_fail out_of_range.mtxd  "outside the 2 x 2 matrix" "$H pattern general\n2 2 1\n3 1 +1 0\n"
expect_fail upper.mtxd         "only the lower triangle"  "$H pattern symmetric\n3 3 1\n1 2 +1 0\n"
expect_fail short.mtxd         "the file ends after 1"    "$H pattern general\n2 2 2\n1 1 +1 0\n"
expect_fail not_dynamic.mtxd   "object must be 'dynamic-matrix'" "%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 1\n"
expect_fail wrong_ext.mtx      "must have the .mtxd or .bmtxd extension" "$H pattern general\n2 2 1\n1 1 +1 0\n"
# Valid: several events of one edge in one timestamp with a valid net effect
expect_ok   net_delete.mtxd    "$H pattern general\n2 2 4\n1 1 +1 0\n1 1 -1 3\n1 1 -1 3\n1 1 +1 3\n"
expect_ok   net_zero.mtxd      "$H pattern general\n2 2 3\n1 1 +1 0\n1 1 -1 3\n1 1 +1 3\n"
expect_ok   valued_neg.mtxd    "$H real general\n2 2 3\n1 1 +1 0 2\n2 2 -1 4 3\n1 1 -1 4 2\n"
# Truncated binary file
cp pattern_general.bmtxd trunc.bmtxd && truncate -s -3 trunc.bmtxd
out=$("$B/test_dynamic" read trunc.bmtxd 2>&1); rc=$?
if [ $rc -ne 0 ] && grep -q "truncated or corrupted" <<<"$out"; then ok; else bad "truncated bmtxd: $out"; fi

echo "== Distributed read"
for f in pattern_general pattern_symmetric real_general real_symmetric integer_general pattern_tall; do
  for np in 4 8; do
    for t in 0 1 2 3 4 5; do
      for o in 0 1; do
        if timeout 60 $MPIRUN -np $np "$B/test_ddynamic" "$f.bmtxd" 2 2 $t $o > dist.log 2>&1; then ok
        else bad "distributed $f np=$np type=$t transpose=$o"; tail -5 dist.log; fi
      done
    done
  done
done
out=$(timeout 60 $MPIRUN -np 4 "$B/test_ddynamic" del_missing.bmtxd 2 2 0 0 2>&1); rc=$?
[ $rc -ne 0 ] && ok || bad "distributed read of a missing file must fail"
"$B/distributed_mmio/mtxd_to_bmtxd" del_missing.mtxd > /dev/null 2>&1 || true
if [ -f del_missing.bmtxd ]; then
  out=$(timeout 60 $MPIRUN -np 4 "$B/test_ddynamic" del_missing.bmtxd 2 2 0 0 2>&1); rc=$?
  if [ $rc -ne 0 ] && grep -q "while it does not exist" <<<"$out"; then ok; else bad "distributed invalid file: rc=$rc"; fi
fi

echo "passed $pass, failed $fail (files in $W)"
[ $fail -eq 0 ]
