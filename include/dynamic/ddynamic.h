#ifndef __DMMIO_DDYNAMIC_H__
#define __DMMIO_DDYNAMIC_H__

// Dynamic matrices: distributed read (.bmtxd only).
//
// Every event of an edge goes to the rank owning (row, col) in the chosen
// partitioning, so each rank holds the complete history of its edges. Each
// rank gets its own base (timestamp 0, global indices) and event array; all
// ranks have the same steps (some may be empty on a rank), so moving forward
// or back keeps them at the same timestamp. Updates need no communication.
//
// Pass nullptr for any output you do not need. Invalid input aborts all ranks
// (MPI_Abort) with a message.

#include "../mmio/mmio.h"
#include "../dmmio/dmmio.h"
#include "events.h"
#include "update.h"

namespace dmmio::dynamic {

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank,
            int grid_rows, int grid_cols, int grid_node_size,
            dmmio::PartitioningType part_type, dmmio::Operation op,
            dmmio::Partitioning** partitioning,
            mmio::COO<IT, VT>** base, mmio::dynamic::EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr, int padding = 1);

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank,
            int grid_rows, int grid_cols, int grid_node_size,
            dmmio::PartitioningType part_type, dmmio::Operation op,
            dmmio::Partitioning** partitioning,
            mmio::CSR<IT, VT>** base, mmio::dynamic::EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr, int padding = 1);

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank,
            int grid_rows, int grid_cols, int grid_node_size,
            dmmio::PartitioningType part_type, dmmio::Operation op,
            dmmio::Partitioning** partitioning,
            mmio::CSC<IT, VT>** base, mmio::dynamic::EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr, int padding = 1);

  template<typename IT, typename VT>
  void read(const char* filename, int comm_size, int rank,
            int grid_rows, int grid_cols, int grid_node_size,
            dmmio::PartitioningType part_type, dmmio::Operation op,
            dmmio::Partitioning** partitioning,
            mmio::CSX<IT, VT>** base, mmio::dynamic::EventArray<IT, VT>** events,
            mmio::MajorDim dim, mmio::Matrix_Metadata* meta = nullptr, int padding = 1);

  /// @brief Reads only the event array (timestamp 0 is still checked, then discarded)
  template<typename IT, typename VT>
  void read_events(const char* filename, int comm_size, int rank,
                   int grid_rows, int grid_cols, int grid_node_size,
                   dmmio::PartitioningType part_type, dmmio::Operation op,
                   dmmio::Partitioning** partitioning,
                   mmio::dynamic::EventArray<IT, VT>** events,
                   mmio::Matrix_Metadata* meta = nullptr, int padding = 1);

} // namespace dmmio::dynamic

#endif // __DMMIO_DDYNAMIC_H__
