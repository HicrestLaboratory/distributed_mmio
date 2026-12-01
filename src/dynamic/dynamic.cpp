#include <string>
#include <vector>

#include "../../include/mmio/io.h"
#include "../../include/dynamic/dio.h"
#include "../../include/dynamic/dynamic.h"

namespace mmio::dynamic {

  namespace {

    using namespace mmio::dynamic::io;

    // Reads the whole file, runs every check and builds the event array.
    // `base` receives the timestamp 0 matrix sorted by (row, col).
    template<typename IT, typename VT>
    Header read_all(const char* filename, std::vector<mmio::Triple<IT, VT>>& base,
                    EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta) {
      std::string name(filename);
      bool binary = is_bmtxd(name);
      if (!binary && !is_mtxd(name))
        fail(fail_local, "%s: dynamic matrices must have the .mtxd or .bmtxd extension", filename);

      FILE* f = fopen(filename, binary ? "rb" : "r");
      if (!f) fail(fail_local, "cannot open %s", filename);

      Header h = read_header(f, binary, fail_local);
      std::vector<RawEvent<IT, VT>> raw;
      read_events<IT, VT>(f, h, 0, h.nevents, raw, fail_local);
      fclose(f);

      if (h.symmetric) mirror_symmetric(raw);

      std::vector<NetEvent<IT, VT>> net;
      combine_and_check(raw, h.pattern, fail_local, base, net);

      if (events) {
        *events = build_event_array<IT, VT>(static_cast<IT>(h.nrows), static_cast<IT>(h.ncols), h.pattern, net);
      }
      set_metadata(meta, h);
      return h;
    }

  } // namespace

  template<typename IT, typename VT>
  void read(const char* filename, mmio::COO<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta) {
    std::vector<mmio::Triple<IT, VT>> b;
    io::Header h = read_all(filename, b, events, meta);
    if (base) *base = io::build_coo(b, static_cast<IT>(h.nrows), static_cast<IT>(h.ncols), h.pattern);
  }

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSR<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta) {
    std::vector<mmio::Triple<IT, VT>> b;
    io::Header h = read_all(filename, b, events, meta);
    if (base) *base = io::build_csr(b, static_cast<IT>(h.nrows), static_cast<IT>(h.ncols), h.pattern);
  }

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSC<IT, VT>** base, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta) {
    std::vector<mmio::Triple<IT, VT>> b;
    io::Header h = read_all(filename, b, events, meta);
    if (base) *base = io::build_csc(b, static_cast<IT>(h.nrows), static_cast<IT>(h.ncols), h.pattern);
  }

  template<typename IT, typename VT>
  void read(const char* filename, mmio::CSX<IT, VT>** base, EventArray<IT, VT>** events,
            mmio::MajorDim dim, mmio::Matrix_Metadata* meta) {
    std::vector<mmio::Triple<IT, VT>> b;
    io::Header h = read_all(filename, b, events, meta);
    if (base) *base = io::build_csx(b, static_cast<IT>(h.nrows), static_cast<IT>(h.ncols), h.pattern, dim);
  }

  template<typename IT, typename VT>
  void read_events(const char* filename, EventArray<IT, VT>** events, mmio::Matrix_Metadata* meta) {
    std::vector<mmio::Triple<IT, VT>> b;
    read_all(filename, b, events, meta);
  }

} // namespace mmio::dynamic

#define DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(IT, VT) \
  template void mmio::dynamic::read(const char*, mmio::COO<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*); \
  template void mmio::dynamic::read(const char*, mmio::CSR<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*); \
  template void mmio::dynamic::read(const char*, mmio::CSC<IT, VT>**, EventArray<IT, VT>**, mmio::Matrix_Metadata*); \
  template void mmio::dynamic::read(const char*, mmio::CSX<IT, VT>**, EventArray<IT, VT>**, mmio::MajorDim, mmio::Matrix_Metadata*); \
  template void mmio::dynamic::read_events(const char*, EventArray<IT, VT>**, mmio::Matrix_Metadata*);

using mmio::dynamic::EventArray;

DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(uint32_t, float)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(uint32_t, double)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(uint64_t, float)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(uint64_t, double)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(int, float)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(int, double)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(int64_t, float)
DYNAMIC_READ_EXPLICIT_TEMPLATE_INST(int64_t, double)
