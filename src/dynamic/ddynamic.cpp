#include <algorithm>
#include <numeric>
#include <string>
#include <vector>
#include <mpi.h>

#include "../../include/dmmio/dmmio.h"
#include "../../include/dmmio/partitioning.h"
#include "../../include/dynamic/dio.h"
#include "../../include/dynamic/ddynamic.h"

namespace dmmio::dynamic {

  namespace {

    using namespace mmio::dynamic::io;
    using mmio::dynamic::EventArray;

    void fail_mpi(const std::string& msg) {
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      fprintf(stderr, "dmmio dynamic [rank %d]: %s\n", rank, msg.c_str());
      fflush(stderr);
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    // Sends each event to the rank owning its edge.
    // Adapted copy of the exchange in dmmio::DCOO_read_f, for dynamic events.
    template<typename IT, typename VT>
    std::vector<RawEvent<IT, VT>> exchange_by_owner(std::vector<RawEvent<IT, VT>>& events,
                                                    Partitioning* part, int comm_size) {
      std::vector<int> owner(events.size());
      for (size_t i = 0; i < events.size(); i++) {
        uint64_t o = dmmio::partitioning::edgeowner::edge2owner(part, events[i].row, events[i].col);
        if (o >= (uint64_t)comm_size)
          fail(fail_mpi, "BUG: edge (%llu, %llu) mapped to rank %llu of %d",
               (unsigned long long)events[i].row + 1, (unsigned long long)events[i].col + 1,
               (unsigned long long)o, comm_size);
        owner[i] = (int)o;
      }

      // Sort by owner, keeping the file order within each owner
      std::vector<size_t> ord(events.size());
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return owner[a] < owner[b]; });
      std::vector<RawEvent<IT, VT>> sorted(events.size());
      for (size_t i = 0; i < ord.size(); i++) sorted[i] = events[ord[i]];
      std::vector<RawEvent<IT, VT>>().swap(events);

      std::vector<int> send_counts(comm_size, 0), recv_counts(comm_size), send_displs(comm_size, 0), recv_displs(comm_size, 0);
      for (int o : owner) send_counts[o]++;
      MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
      for (int r = 1; r < comm_size; r++) {
        send_displs[r] = send_displs[r - 1] + send_counts[r - 1];
        recv_displs[r] = recv_displs[r - 1] + recv_counts[r - 1];
      }
      long long total = (long long)recv_displs[comm_size - 1] + recv_counts[comm_size - 1];
      if (total > INT32_MAX) fail(fail_mpi, "too many events for one rank (%lld)", total);

      // One MPI element per event, so counts are numbers of events
      MPI_Datatype event_type;
      MPI_Type_contiguous((int)sizeof(RawEvent<IT, VT>), MPI_BYTE, &event_type);
      MPI_Type_commit(&event_type);
      std::vector<RawEvent<IT, VT>> received((size_t)total);
      MPI_Alltoallv(sorted.data(), send_counts.data(), send_displs.data(), event_type,
                    received.data(), recv_counts.data(), recv_displs.data(), event_type, MPI_COMM_WORLD);
      MPI_Type_free(&event_type);
      return received;
    }

    // Union of the timestamps of all ranks
    std::vector<uint32_t> all_ranks_times(const std::vector<uint32_t>& local, int comm_size) {
      int n = (int)local.size();
      std::vector<int> counts(comm_size), displs(comm_size, 0);
      MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
      for (int r = 1; r < comm_size; r++) displs[r] = displs[r - 1] + counts[r - 1];
      std::vector<uint32_t> all((size_t)displs[comm_size - 1] + counts[comm_size - 1]);
      MPI_Allgatherv(local.data(), n, MPI_UINT32_T, all.data(), counts.data(), displs.data(), MPI_UINT32_T, MPI_COMM_WORLD);
      std::sort(all.begin(), all.end());
      all.erase(std::unique(all.begin(), all.end()), all.end());
      return all;
    }

    // Reads, distributes and checks; builds the event array. Returns the base entries
    // of this rank and the (padded) matrix size used by the partitioning.
    template<typename IT, typename VT>
    void read_all(const char* filename, int comm_size, int rank,
                  int grid_rows, int grid_cols, int grid_node_size,
                  PartitioningType part_type, Operation op, int padding,
                  Partitioning** partitioning, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta,
                  std::vector<mmio::Triple<IT, VT>>& base, IT& nrows, IT& ncols, bool& pattern) {
      if (!is_bmtxd(filename))
        fail(fail_mpi, "%s: the distributed read supports only .bmtxd files", filename);
      FILE* f = fopen(filename, "rb");
      if (!f) fail(fail_mpi, "cannot open %s", filename);
      Header h = read_header(f, true, fail_mpi);

      // Equal slice of the events stored in the file
      uint64_t q = h.nevents / comm_size, rem = h.nevents % comm_size;
      uint64_t first = q * rank + std::min<uint64_t>(rank, rem);
      uint64_t count = q + ((uint64_t)rank < rem ? 1 : 0);
      std::vector<RawEvent<IT, VT>> raw;
      read_events<IT, VT>(f, h, first, count, raw, fail_mpi);
      fclose(f);
      if (h.symmetric) mirror_symmetric(raw);

      // Same padding as dmmio::DCOO_read_f
      nrows = static_cast<IT>(h.nrows);
      ncols = static_cast<IT>(h.ncols);
      while (nrows % (grid_rows * grid_node_size * padding) != 0 && nrows % (grid_cols * padding)) nrows++;
      while (ncols % (grid_rows * grid_node_size * padding) != 0 && ncols % (grid_cols * padding)) ncols++;

      Partitioning* part = dmmio::Partitioning_create(nrows, ncols, grid_rows, grid_cols, grid_node_size, part_type, op);
      std::vector<RawEvent<IT, VT>> mine = exchange_by_owner(raw, part, comm_size);

      // Every rank holds the full history of its edges: the checks are complete
      std::vector<NetEvent<IT, VT>> net;
      combine_and_check(mine, h.pattern, fail_mpi, base, net);

      if (events) {
        std::vector<uint32_t> times = all_ranks_times(distinct_times(net), comm_size);
        *events = build_event_array<IT, VT>(nrows, ncols, h.pattern, net, &times);
      }
      if (partitioning) *partitioning = part;
      else dmmio::Partitioning_destroy(&part);
      set_metadata(meta, h);
      pattern = h.pattern;
    }

  } // namespace

#define DDYNAMIC_READ_BODY(BUILD)                                                         \
    std::vector<mmio::Triple<IT, VT>> b;                                                  \
    IT nrows, ncols;                                                                      \
    bool pattern;                                                                         \
    read_all<IT, VT>(filename, comm_size, rank, grid_rows, grid_cols, grid_node_size,     \
                     part_type, op, padding, partitioning, events, meta, b, nrows, ncols, pattern); \
    if (base) *base = BUILD;

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank, int grid_rows, int grid_cols, int grid_node_size,
            PartitioningType part_type, Operation op, Partitioning** partitioning,
            mmio::COO<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta, int padding) {
    DDYNAMIC_READ_BODY(build_coo(b, nrows, ncols, pattern))
  }

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank, int grid_rows, int grid_cols, int grid_node_size,
            PartitioningType part_type, Operation op, Partitioning** partitioning,
            mmio::CSR<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta, int padding) {
    DDYNAMIC_READ_BODY(build_csr(b, nrows, ncols, pattern))
  }

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank, int grid_rows, int grid_cols, int grid_node_size,
            PartitioningType part_type, Operation op, Partitioning** partitioning,
            mmio::CSC<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta, int padding) {
    DDYNAMIC_READ_BODY(build_csc(b, nrows, ncols, pattern))
  }

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank, int grid_rows, int grid_cols, int grid_node_size,
            PartitioningType part_type, Operation op, Partitioning** partitioning,
            mmio::CSX<IT, VT>** base, EventArray<IT, VT>** events, mmio::MajorDim dim,
            mmio::Matrix_Metadata* meta, int padding) {
    DDYNAMIC_READ_BODY(build_csx(b, nrows, ncols, pattern, dim))
  }

  template<typename IT, typename VT>
  void read_events(const char* filename, int comm_size, int rank, int grid_rows, int grid_cols, int grid_node_size,
                   PartitioningType part_type, Operation op, Partitioning** partitioning,
                   EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta, int padding) {
    mmio::COO<IT, VT>** base = nullptr;
    DDYNAMIC_READ_BODY(nullptr)
  }

#undef DDYNAMIC_READ_BODY

} // namespace dmmio::dynamic

#define DDYNAMIC_EXPLICIT_TEMPLATE_INST(IT, VT) \
  template void dmmio::dynamic::read(const char*, int, int, int, int, int, dmmio::PartitioningType, dmmio::Operation, dmmio::Partitioning**, mmio::COO<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*, int); \
  template void dmmio::dynamic::read(const char*, int, int, int, int, int, dmmio::PartitioningType, dmmio::Operation, dmmio::Partitioning**, mmio::CSR<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*, int); \
  template void dmmio::dynamic::read(const char*, int, int, int, int, int, dmmio::PartitioningType, dmmio::Operation, dmmio::Partitioning**, mmio::CSC<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*, int); \
  template void dmmio::dynamic::read(const char*, int, int, int, int, int, dmmio::PartitioningType, dmmio::Operation, dmmio::Partitioning**, mmio::CSX<IT, VT>**, EventArray<IT, VT>**, mmio::MajorDim, mmio::Matrix_Metadata*, int); \
  template void dmmio::dynamic::read_events(const char*, int, int, int, int, int, dmmio::PartitioningType, dmmio::Operation, dmmio::Partitioning**, EventArray<IT, VT>**, mmio::Matrix_Metadata*, int);

using mmio::dynamic::EventArray;

DDYNAMIC_EXPLICIT_TEMPLATE_INST(uint32_t, float)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(uint32_t, double)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(uint64_t, float)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(uint64_t, double)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(int, float)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(int, double)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(int64_t, float)
DDYNAMIC_EXPLICIT_TEMPLATE_INST(int64_t, double)
