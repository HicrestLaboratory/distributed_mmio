#ifndef __DMMIO_DYNAMIC_DIO_H__
#define __DMMIO_DYNAMIC_DIO_H__

// Building blocks shared by the local read, the distributed read and the
// converter: parsing and writing of .mtxd/.bmtxd files, the validity checks,
// and the construction of the base matrix and of the event array.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../mmio/mmio.h"
#include "events.h"

namespace mmio::dynamic::io {

  /// @brief Called on any error with a message. Must not return
  /// (the local read exits, the distributed read calls MPI_Abort).
  typedef void (*FailFn)(const std::string& msg);

  /// @brief Prints `msg` and exits with EXIT_FAILURE
  [[noreturn]] void fail_local(const std::string& msg);

  /// @brief printf-style helper that formats the message, calls `fn` and never returns
  [[noreturn]] void fail(FailFn fn, const char* fmt, ...);

  bool is_mtxd(const std::string& filename);
  bool is_bmtxd(const std::string& filename);

  /// @brief Contents of the header of a .mtxd/.bmtxd file
  struct Header {
    uint64_t nrows = 0, ncols = 0, nevents = 0;
    bool binary = false;
    bool pattern = false;
    bool integer = false;    // integer values (otherwise real), meaningless for pattern
    bool symmetric = false;
    uint8_t idx_bytes = 0;   // binary only
    uint8_t val_bytes = 0;   // binary only, 0 for pattern
    std::string comments;    // '%' lines after the banner, with their newlines
    long data_offset = 0;    // file offset of the first event
  };

  /// @brief Size in bytes of one .bmtxd record
  size_t record_size(const Header& h);

  /// @brief Reads and validates the header. Leaves `f` at the first event.
  Header read_header(FILE* f, bool binary, FailFn fn);

  /// @brief Writes the header (banner, comments, size line)
  void write_header(FILE* f, const Header& h);

  /// @brief Copies header information into the metadata struct
  void set_metadata(mmio::Matrix_Metadata* meta, const Header& h);

  /// @brief One event as stored in the file (0-based indices)
  template<typename IT, typename VT>
  struct RawEvent {
    IT row;
    IT col;
    uint32_t time;
    int8_t op;       // +1 or -1
    uint64_t pos;    // position in the file (0-based), used for ordering and messages
    VT val;          // 0 for pattern matrices
  };

  /// @brief Reads events `first .. first+count-1`, checking each one
  /// (indices, op, value, lower triangle for symmetric files).
  /// Text files can only be read sequentially: `f` must be right after the
  /// header and `first` must be 0.
  template<typename IT, typename VT>
  void read_events(FILE* f, const Header& h, uint64_t first, uint64_t count,
                   std::vector<RawEvent<IT, VT>>& out, FailFn fn);

  /// @brief Writes events in the format given by `h.binary`
  template<typename IT, typename VT>
  void write_events(FILE* f, const Header& h, const std::vector<RawEvent<IT, VT>>& events);

  /// @brief Symmetric files: adds the mirrored event of every off-diagonal event
  template<typename IT, typename VT>
  void mirror_symmetric(std::vector<RawEvent<IT, VT>>& events);

  /// @brief A net event (one per edge and timestamp >= 1)
  template<typename IT, typename VT>
  struct NetEvent {
    IT row;
    IT col;
    uint32_t time;
    Kind kind;
    VT val;
  };

  /// @brief Combines the events of each edge and timestamp into one net event and
  /// checks the history of every edge. Errors are reported through `fn`:
  ///   - a deletion at timestamp 0
  ///   - pattern matrices: inserting an existing edge, deleting a missing one
  ///     (also from the net effect of several events in one timestamp)
  /// On return, `base` holds the matrix at timestamp 0 sorted by (row, col)
  /// and `net` the net events of the timestamps >= 1. `events` is consumed.
  template<typename IT, typename VT>
  void combine_and_check(std::vector<RawEvent<IT, VT>>& events, bool pattern, FailFn fn,
                         std::vector<mmio::Triple<IT, VT>>& base,
                         std::vector<NetEvent<IT, VT>>& net);

  /// @brief Builds the event array from the net events.
  /// If `all_times` is given, the array gets one step per value in it
  /// (possibly empty), otherwise one step per timestamp present in `net`.
  template<typename IT, typename VT>
  EventArray<IT, VT>* build_event_array(IT nrows, IT ncols, bool pattern,
                                        std::vector<NetEvent<IT, VT>>& net,
                                        const std::vector<uint32_t>* all_times = nullptr);

  /// @brief Distinct timestamps of the net events, ascending
  template<typename IT, typename VT>
  std::vector<uint32_t> distinct_times(const std::vector<NetEvent<IT, VT>>& net);

  /// @brief Base builders from entries sorted by (row, col). Values are allocated
  /// only for valued matrices.
  template<typename IT, typename VT>
  mmio::COO<IT, VT>* build_coo(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern);

  template<typename IT, typename VT>
  mmio::CSR<IT, VT>* build_csr(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern);

  template<typename IT, typename VT>
  mmio::CSC<IT, VT>* build_csc(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern);

  template<typename IT, typename VT>
  mmio::CSX<IT, VT>* build_csx(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern, mmio::MajorDim dim);

} // namespace mmio::dynamic::io

#endif // __DMMIO_DYNAMIC_DIO_H__
