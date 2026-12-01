// Distributed read of a dynamic matrix (.bmtxd): every rank gets the base and
// the events of the edges it owns, and all ranks move through time together.
#include <cstdio>
#include <cstdlib>
#include <mpi.h>

#include <dmmio/dmmio.h>
#include <dynamic/ddynamic.h>

using namespace mmio::dynamic;

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc != 2 || size % 4 != 0) {
    if (rank == 0) fprintf(stderr, "usage: mpirun -np <multiple of 4> %s <file.bmtxd>\n", argv[0]);
    MPI_Finalize();
    return 1;
  }

  // 2 x 2 grid, size/4 ranks per grid cell
  dmmio::Partitioning* part;
  mmio::COO<uint32_t, double>* A;
  EventArray<uint32_t, double>* ev;
  dmmio::dynamic::read(argv[1], size, rank, 2, 2, size / 4, dmmio::PartitioningType::Naive,
                       dmmio::Operation::None, &part, &A, &ev);

  do {
    long long nnz = A->nnz, total;
    MPI_Reduce(&nnz, &total, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) printf("time %u: %lld nonzeros in total\n", current_time(ev), total);
  } while (step_forward(A, ev));

  mmio::COO_destroy(&A);
  EventArray_destroy(&ev);
  dmmio::Partitioning_destroy(&part);
  MPI_Finalize();
  return 0;
}
