// A stand-in for an nccl-tests binary. It calls the extension hooks in the same order
// and with the same shapes as all_reduce_perf would, then exits with FAKE_RC.
// No GPU, NCCL or MPI involved. Environment knobs, with defaults:
//   FAKE_RC is the exit and result code, default 0. FAKE_WRITER default 1. FAKE_NDEV default 4.
//   FAKE_NSIZES default 10. FAKE_ERR is an NCCL error text. FAKE_WRONG, when set, gives
//   size 3 three wrong elements. FAKE_CPUTIME, when set, reports the times as CPU time.
//   FAKE_CYCLES repeats the sweep, as -N does. FAKE_TYPES runs one sweep per data type, up to 3,
//   outside the cycles as -d all does. FAKE_OOB and FAKE_CHECK set the footer counts.
//   FAKE_SHARED_RUN_ID, when set, is the run id a non-writer process receives from rank 0, and
//   FAKE_NO_SHARE skips the run id exchange, as a build without MPI may. FAKE_NO_END skips
//   the end-of-run gather, as an older fork does. FAKE_PAYLOAD_OUT saves what this process hands
//   to rank 0, and FAKE_PEER_PAYLOAD adds a saved one as a second process on the writer.
//   FAKE_NPROCS is the process count the end-of-run hook is told, default 1.
//   FAKE_MIN, FAKE_MAX, FAKE_STEP and FAKE_FACTOR are the size settings run_config reports,
//   default 8, 1G, 0 and 2. FAKE_SIZES, a comma list, replaces the doubling sizes of each cycle,
//   for example the rounded byte counts of a -b 8 -e 16 -i 1 float sweep.
//   FAKE_CHATTER prints that many extra lines to stdout, as a run with NCCL_DEBUG=INFO does.
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <vector>

#include "nccl_tests_ext.h"

static int envi(const char *n, int d) { const char *v = getenv(n); return v && *v ? atoi(v) : d; }

int main(int argc, char **argv, char **envp) {
  int rc = envi("FAKE_RC", 0), writer = envi("FAKE_WRITER", 1);
  int ndev = envi("FAKE_NDEV", 4), nsizes = envi("FAKE_NSIZES", 10);

  nccl_tests_ext_init(argc, argv, envp);
  // The run id exchange, as the fork does it right after MPI init. A writer is rank 0.
  if (!getenv("FAKE_NO_SHARE")) {
    char run_id[64] = {0};
    if (writer) nccl_tests_ext_run_id(run_id, sizeof(run_id));
    else if (getenv("FAKE_SHARED_RUN_ID")) snprintf(run_id, sizeof(run_id), "%s", getenv("FAKE_SHARED_RUN_ID"));
    nccl_tests_ext_run_id_shared(run_id);
  }
  printf("# nccl-tests version 2.18.3 nccl-headers=22104 nccl-library=23102\n");
  printf("# Collective test starting: all_reduce_perf\n");
  if (getenv("FAKE_CRASH")) {
    // A test that dies mid-run: its last line must still reach stdout.
    printf("NCCL WARN fake last words before a crash\n");
    fflush(stdout);
    abort();
  }
  for (int i = 0, n = envi("FAKE_CHATTER", 0); i < n; ++i)
    printf("NCCL INFO fake debug line %06d of a run that prints a lot\n", i);
  nccl_tests_ext_identify_writer(writer);
  const char *fmax = getenv("FAKE_MAX");
  nccl_tests_ext_run_config("all_reduce_perf", "2.18.3", 22104, 23102, 12040,
                            1, ndev, (size_t)envi("FAKE_MIN", 8),
                            fmax && *fmax ? (size_t)strtoull(fmax, nullptr, 10) : (size_t)(1ULL << 30),
                            (size_t)envi("FAKE_STEP", 0), (size_t)envi("FAKE_FACTOR", 2),
                            5, 20, 1, 1, 0, 0, 0);
  // Every process contributes its local info before the gather, as the fork does.
  char local[1024];
  nccl_tests_ext_local_info(local, sizeof(local));
  for (int i = 0; i < ndev; ++i) {
    char pci[32]; snprintf(pci, sizeof(pci), "0000:%02x:00", 0x1b + i);
    // Device 0 has a uuid only, 1 a serial only, 2 neither, 3 both. Devices 1 and 3 share a
    // serial, as two GPUs of one GB300 module do.
    char uuid[48]; snprintf(uuid, sizeof(uuid), "GPU-663051f8-43a9-e63c-6886-da4b882cd7%02x", i);
    nccl_tests_ext_device(i, 0, 4242, i < 2 ? "fakehost-01" : "fakehost-02", i, pci, "NVIDIA GB300 ",
                          (i % 2) ? "1650123456789" : "unknown",
                          (i == 0 || i == 3) ? uuid : "unknown",
                          i == 0 ? "97.00.D0.00.5B" : "unknown", i < 2 ? 0 : 1,
                          i < 2 ? "0-71" : "72-143", i < 2 ? "0" : "1", local);
  }
  int cycles = envi("FAKE_CYCLES", 1), ntypes = envi("FAKE_TYPES", 1);
  std::vector<unsigned long long> sizes;
  if (const char *list = getenv("FAKE_SIZES")) {
    for (const char *p = list; *p;) {
      char *end;
      sizes.push_back(strtoull(p, &end, 10));
      p = *end == ',' ? end + 1 : end;
      if (end == p && *p) break;
    }
  } else {
    for (unsigned long long size = 8, i = 0; i < (unsigned long long)nsizes; ++i, size *= 2) sizes.push_back(size);
  }
  const char *types[] = {"float", "half", "double"};
  for (int t = 0; t < ntypes && t < 3; ++t) {
  for (int cyc = 0; cyc < cycles; ++cyc) {
  for (int i = 0; i < (int)sizes.size(); ++i) {
    unsigned long long size = sizes[i];
    nccl_tests_ext_size_begin(size, size / 4, types[t], "sum", -1);
    int cpu = getenv("FAKE_CPUTIME") ? 1 : 0;
    nccl_tests_ext_size_result(1, 12.5 + i, size / 1e3, 100.0 + i, 1, 0, cpu);
    nccl_tests_ext_size_result(0, 12.0 + i, size / 1e3, 101.0 + i, 1, (i == 3 && getenv("FAKE_WRONG")) ? 3 : 0, cpu);
  }
  }
  }
  nccl_tests_ext_footer(envi("FAKE_OOB", 0), 150.25, getenv("FAKE_CHECK") ? atof(getenv("FAKE_CHECK")) : -1,
                        "11111111-2222-4333-8444-555555555555");
  // The end-of-run gather, as the fork does it before MPI_Finalize.
  if (!getenv("FAKE_NO_END")) {
    const char *data = nullptr;
    size_t len = 0;
    nccl_tests_ext_process_end(envi("FAKE_NPROCS", 1), &data, &len);
    if (getenv("FAKE_PAYLOAD_OUT")) {
      FILE *f = fopen(getenv("FAKE_PAYLOAD_OUT"), "wb");
      if (f) { if (data && len) fwrite(data, 1, len, f); fclose(f); }
    }
    if (writer) {
      std::string peer;
      if (getenv("FAKE_PEER_PAYLOAD")) {
        FILE *f = fopen(getenv("FAKE_PEER_PAYLOAD"), "rb");
        if (f) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof(buf), f)) > 0) peer.append(buf, n); fclose(f); }
      }
      const char *ptrs[2] = {data, peer.data()};
      size_t lens[2] = {len, peer.size()};
      nccl_tests_ext_process_end_gathered(peer.empty() ? 1 : 2, ptrs, lens);
    }
  }
  if (getenv("FAKE_ERR")) nccl_tests_ext_error(getenv("FAKE_ERR"));
  printf("# Collective test concluded: all_reduce_perf\n");
  nccl_tests_ext_finalize(rc);
  return rc;
}
