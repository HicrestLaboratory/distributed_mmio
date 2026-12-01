#ifndef __DMMIO_DYNAMIC_H__
#define __DMMIO_DYNAMIC_H__

// Dynamic matrices (.mtxd text, .bmtxd binary): local read.
//
// A read produces two independent parts:
//   - the base: the matrix at timestamp 0, as a standard mmio structure
//     (COO, CSR, CSC or CSX), freed with its usual *_destroy function;
//   - the event array: the net changes of the timestamps >= 1, freed with
//     EventArray_destroy.
// Pass nullptr for a part you do not need. Any invalid input aborts the
// program with a message.

#include "../mmio/mmio.h"
#include "events.h"
#include "update.h"

namespace mmio::dynamic {

  template<typename IT, typename VT>
  void read(const char* filename, mmio::COO<IT, VT>** base, EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr);

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSR<IT, VT>** base, EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr);

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSC<IT, VT>** base, EventArray<IT, VT>** events,
            mmio::Matrix_Metadata* meta = nullptr);

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSX<IT, VT>** base, EventArray<IT, VT>** events,
            mmio::MajorDim dim, mmio::Matrix_Metadata* meta = nullptr);

  /// @brief Reads only the event array (timestamp 0 is still checked, then discarded)
  template<typename IT, typename VT>
  void read_events(const char* filename, EventArray<IT, VT>** events,
                   mmio::Matrix_Metadata* meta = nullptr);

} // namespace mmio::dynamic

#endif // __DMMIO_DYNAMIC_H__
