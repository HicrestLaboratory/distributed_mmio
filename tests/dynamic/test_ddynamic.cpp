// Distributed test: the distributed read must hold, over all ranks, exactly
// what the local read holds, with every edge on its owner and the same steps
// everywhere, at every position forward and back.
//
//   mpirun -np <P> test_ddynamic <file.bmtxd> <grid_rows> <grid_cols> <part_type> <transpose>

#include <mpi.h>
#include <dmmio/partitioning.h>
#include <dynamic/dynamic.h>
#include <dynamic/ddynamic.h>

#include "common.h"

using namespace mmio::dynamic;
using dtest::State;

struct Item { uint64_t r, c; double v; };

// Union of the states of all ranks (on every rank)
static State gather(const State& local) {
  std::vector<Item> mine;
  for (auto& [k, v] : local) mine.push_back({k.first, k.second, v});
  int size; MPI_Comm_size(MPI_COMM_WORLD, &size);
  int n = (int)(mine.size() * sizeof(Item));
  std::vector<int> counts(size), displs(size, 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int r = 1; r < size; r++) displs[r] = displs[r - 1] + counts[r - 1];
  std::vector<Item> all((displs[size - 1] + counts[size - 1]) / sizeof(Item));
  MPI_Allgatherv(mine.data(), n, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);
  State s;
  for (auto& it : all) {
    CHECK(!s.count({it.r, it.c}), "edge (%llu, %llu) on two ranks", (unsigned long long)it.r, (unsigned long long)it.c);
    s[{it.r, it.c}] = it.v;
  }
  return s;
}

static int all_ok(int ok) { int r; MPI_Allreduce(&ok, &r, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD); return r; }

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc != 6) {
    if (rank == 0) fprintf(stderr, "usage: %s <file.bmtxd> <grid_rows> <grid_cols> <part_type> <transpose>\n", argv[0]);
    MPI_Finalize();
    return EXIT_FAILURE;
  }
  const char* file = argv[1];
  int gr = atoi(argv[2]), gc = atoi(argv[3]);
  auto pt = (dmmio::PartitioningType)atoi(argv[4]);
  auto op = atoi(argv[5]) ? dmmio::Operation::Transpose : dmmio::Operation::None;
  int node = size / (gr * gc);

  // Reference: local read on every rank
  mmio::COO<uint32_t, double>* ref; EventArray<uint32_t, double>* ref_ev;
  read(file, &ref, &ref_ev);

  dmmio::Partitioning* part;
  mmio::CSR<uint32_t, double>* A; EventArray<uint32_t, double>* ev;
  dmmio::dynamic::read(file, size, rank, gr, gc, node, pt, op, &part, &A, &ev);

  // Same steps on every rank, equal to the local read
  CHECK(ev->nsteps == ref_ev->nsteps, "rank %d: %u steps, expected %u", rank, ev->nsteps, ref_ev->nsteps);
  for (uint32_t s = 0; s < std::min(ev->nsteps, ref_ev->nsteps); s++)
    CHECK(ev->times[s] == ref_ev->times[s], "rank %d: step %u time %u, expected %u", rank, s, ev->times[s], ref_ev->times[s]);

  // Every base entry and event belongs to this rank
  State local = dtest::to_state(A);
  for (auto& [k, v] : local)
    CHECK(dmmio::partitioning::edgeowner::edge2owner(part, k.first, k.second) == (uint64_t)rank, "rank %d holds a base edge it does not own", rank);
  for (size_t k = 0; k < ev->nevents; k++)
    CHECK(dmmio::partitioning::edgeowner::edge2owner(part, ev->row[k], ev->col[k]) == (uint64_t)rank, "rank %d holds an event it does not own", rank);

  // Same state as the local read at every position, forward and back
  auto compare = [&](const char* when) {
    State all = gather(dtest::to_state(A));
    CHECK(all == dtest::to_state(ref), "rank %d: distributed state differs at time %u (%s)", rank, current_time(ev), when);
    CHECK(current_time(ev) == current_time(ref_ev), "rank %d: ranks at different times", rank);
  };
  compare("start");
  while (true) {
    bool moved = step_forward(A, ev);
    step_forward(ref, ref_ev);
    if (!moved) break;
    compare("forward");
  }
  while (true) {
    bool moved = step_back(A, ev);
    step_back(ref, ref_ev);
    if (!moved) break;
    compare("backward");
  }

  // Events-only distributed read gives the same event array
  EventArray<uint32_t, double>* ev2;
  dmmio::dynamic::read_events(file, size, rank, gr, gc, node, pt, op, (dmmio::Partitioning**)nullptr, &ev2);
  CHECK(ev2->nevents == ev->nevents && ev2->nsteps == ev->nsteps, "rank %d: read_events differs", rank);
  EventArray_destroy(&ev2);

  int ok = all_ok(dtest::failures == 0);
  if (rank == 0) printf("%s: %d ranks, grid %dx%dx%d, type %d, transpose %d: %s\n", file, size, gr, gc, node, atoi(argv[4]), atoi(argv[5]), ok ? "OK" : "FAILED");

  mmio::CSR_destroy(&A);
  EventArray_destroy(&ev);
  mmio::COO_destroy(&ref);
  EventArray_destroy(&ref_ev);
  dmmio::Partitioning_destroy(&part);
  MPI_Finalize();
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
