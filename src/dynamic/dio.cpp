#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../../include/mmio/io.h"
#include "../../include/dynamic/dio.h"

namespace mmio::dynamic::io {

  /********************* Errors ***************************/

  void fail_local(const std::string& msg) {
    fprintf(stderr, "dmmio dynamic: %s\n", msg.c_str());
    fflush(stderr);
    exit(EXIT_FAILURE);
  }

  void fail(FailFn fn, const char* fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    fn(std::string(buf));
    std::abort(); // `fn` must not return
  }

  /********************* Header ***************************/

  static bool ends_with(const std::string& s, const char* suffix) {
    size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
  }

  bool is_mtxd(const std::string& filename)  { return ends_with(filename, ".mtxd"); }
  bool is_bmtxd(const std::string& filename) { return ends_with(filename, ".bmtxd"); }

  size_t record_size(const Header& h) {
    return 2 * (size_t)h.idx_bytes + 1 + sizeof(uint32_t) + (h.pattern ? 0 : h.val_bytes);
  }

  static void lowercase(char* s) {
    for (; *s; ++s) *s = (char)tolower((unsigned char)*s);
  }

  static bool is_blank(const char* s) {
    for (; *s; ++s) if (!isspace((unsigned char)*s)) return false;
    return true;
  }

  // Reads one line, failing if it does not fit in the buffer
  static bool read_line(FILE* f, char* line, size_t size, FailFn fn, const char* what) {
    if (!fgets(line, (int)size, f)) return false;
    size_t len = strlen(line);
    if (len == size - 1 && line[len - 1] != '\n' && !feof(f))
      fail(fn, "%s: line too long (more than %zu characters)", what, size - 2);
    return true;
  }

  Header read_header(FILE* f, bool binary, FailFn fn) {
    Header h;
    h.binary = binary;
    char line[MM_MAX_LINE_LENGTH];

    if (!read_line(f, line, sizeof(line), fn, "header"))
      fail(fn, "empty file");

    char banner[MM_MAX_TOKEN_LENGTH], object[MM_MAX_TOKEN_LENGTH], format[MM_MAX_TOKEN_LENGTH];
    char field[MM_MAX_TOKEN_LENGTH], symmetry[MM_MAX_TOKEN_LENGTH], extra[MM_MAX_TOKEN_LENGTH];
    unsigned idx_bytes = 0, val_bytes = 0;
    int ntokens = sscanf(line, "%63s %63s %63s %63s %63s %u %u %63s",
                         banner, object, format, field, symmetry, &idx_bytes, &val_bytes, extra);

    if (ntokens < 1 || strcmp(banner, MatrixMarketBanner) != 0)
      fail(fn, "header: the first line must start with %s", MatrixMarketBanner);
    if (ntokens < 5)
      fail(fn, "header: expected '%s dynamic-matrix coordinate <field> <symmetry>%s'",
           MatrixMarketBanner, binary ? " <idx_bytes> <val_bytes>" : "");
    lowercase(object); lowercase(format); lowercase(field); lowercase(symmetry);

    if (strcmp(object, "dynamic-matrix") != 0)
      fail(fn, "header: object must be 'dynamic-matrix', found '%s'", object);
    if (strcmp(format, MM_COORDINATE_STR) != 0)
      fail(fn, "header: format must be 'coordinate', found '%s'", format);

    if      (strcmp(field, MM_PATTERN_STR) == 0) h.pattern = true;
    else if (strcmp(field, MM_INT_STR) == 0)     h.integer = true;
    else if (strcmp(field, MM_REAL_STR) != 0)
      fail(fn, "header: field must be real, integer or pattern, found '%s'", field);

    if      (strcmp(symmetry, MM_SYMM_STR) == 0) h.symmetric = true;
    else if (strcmp(symmetry, MM_GENERAL_STR) != 0)
      fail(fn, "header: symmetry must be general or symmetric, found '%s'", symmetry);

    if (binary) {
      if (ntokens != 7)
        fail(fn, "header: a .bmtxd banner must end with <idx_bytes> <val_bytes>");
      if (idx_bytes != 1 && idx_bytes != 2 && idx_bytes != 4 && idx_bytes != 8)
        fail(fn, "header: idx_bytes must be 1, 2, 4 or 8, found %u", idx_bytes);
      if (h.pattern ? val_bytes != 0 : (val_bytes != 4 && val_bytes != 8))
        fail(fn, "header: val_bytes must be %s, found %u", h.pattern ? "0 for pattern matrices" : "4 or 8", val_bytes);
      h.idx_bytes = (uint8_t)idx_bytes;
      h.val_bytes = (uint8_t)val_bytes;
    } else if (ntokens != 5) {
      fail(fn, "header: unexpected tokens after the symmetry in a .mtxd banner");
    }

    // Comment lines, then the size line
    while (true) {
      if (!read_line(f, line, sizeof(line), fn, "header"))
        fail(fn, "header: missing size line '<nrows> <ncols> <nevents>'");
      if (line[0] == '%') { h.comments += line; continue; }
      if (is_blank(line)) continue;
      break;
    }
    unsigned long long nrows, ncols, nevents;
    char rest[2];
    if (sscanf(line, "%llu %llu %llu %1s", &nrows, &ncols, &nevents, rest) != 3)
      fail(fn, "header: the size line must be '<nrows> <ncols> <nevents>'");
    if (nrows == 0 || ncols == 0)
      fail(fn, "header: the matrix must have at least one row and one column");
    if (h.symmetric && nrows != ncols)
      fail(fn, "header: a symmetric matrix must be square (%llu x %llu)", nrows, ncols);
    h.nrows = nrows; h.ncols = ncols; h.nevents = nevents;
    h.data_offset = ftell(f);

    if (binary) {
      if (h.idx_bytes < mmio::io::required_bytes(std::max(h.nrows, h.ncols)))
        fail(fn, "header: idx_bytes = %u is too small for a %llu x %llu matrix", idx_bytes, nrows, ncols);
      // The file size must match the number of records exactly
      fseek(f, 0, SEEK_END);
      long end = ftell(f);
      unsigned long long expected = (unsigned long long)h.data_offset + h.nevents * record_size(h);
      if ((unsigned long long)end != expected)
        fail(fn, "file size is %ld bytes, expected %llu for %llu events (truncated or corrupted file)",
             end, expected, nevents);
      fseek(f, h.data_offset, SEEK_SET);
    }
    return h;
  }

  void write_header(FILE* f, const Header& h) {
    fprintf(f, "%s dynamic-matrix coordinate %s %s", MatrixMarketBanner,
            h.pattern ? MM_PATTERN_STR : (h.integer ? MM_INT_STR : MM_REAL_STR),
            h.symmetric ? MM_SYMM_STR : MM_GENERAL_STR);
    if (h.binary) fprintf(f, " %u %u", (unsigned)h.idx_bytes, (unsigned)h.val_bytes);
    fprintf(f, "\n%s", h.comments.c_str());
    if (!h.comments.empty() && h.comments.back() != '\n') fprintf(f, "\n");
    fprintf(f, "%llu %llu %llu\n", (unsigned long long)h.nrows, (unsigned long long)h.ncols,
            (unsigned long long)h.nevents);
  }

  void set_metadata(mmio::Matrix_Metadata* meta, const Header& h) {
    if (!meta) return;
    meta->value_type = h.pattern ? mmio::ValueType::Pattern : (h.integer ? mmio::ValueType::Integer : mmio::ValueType::Real);
    meta->value_bytes = h.val_bytes;
    meta->index_bytes = h.idx_bytes;
    meta->is_symmetric = h.symmetric;
    meta->is_pattern = h.pattern;
    meta->mm_header = std::string(MatrixMarketBanner) + " dynamic-matrix coordinate "
      + (h.pattern ? MM_PATTERN_STR : (h.integer ? MM_INT_STR : MM_REAL_STR)) + " "
      + (h.symmetric ? MM_SYMM_STR : MM_GENERAL_STR);
    meta->mm_header_body = h.comments;
  }

  /********************* Events ***************************/

  // Checks shared by the text and binary parsers
  template<typename IT, typename VT>
  static void check_event(const Header& h, const RawEvent<IT, VT>& e, FailFn fn) {
    if (h.pattern) return;
    if (e.val == static_cast<VT>(0))
      fail(fn, "event %llu: value 0 is not allowed", (unsigned long long)e.pos + 1);
  }

  template<typename IT, typename VT>
  static void check_triangle(const Header& h, const RawEvent<IT, VT>& e, FailFn fn) {
    if (h.symmetric && e.row < e.col)
      fail(fn, "event %llu: symmetric files store only the lower triangle (row >= col), found (%llu, %llu)",
           (unsigned long long)e.pos + 1, (unsigned long long)e.row + 1, (unsigned long long)e.col + 1);
  }

  // Parses an unsigned integer field, rejecting signs and missing digits
  static bool parse_uint(char*& p, unsigned long long& out) {
    while (isspace((unsigned char)*p)) ++p;
    if (!isdigit((unsigned char)*p)) return false;
    errno = 0;
    char* end;
    out = strtoull(p, &end, 10);
    if (errno == ERANGE || end == p) return false;
    p = end;
    return true;
  }

  template<typename IT, typename VT>
  static void read_text_events(FILE* f, const Header& h, uint64_t count,
                               std::vector<RawEvent<IT, VT>>& out, FailFn fn) {
    char line[MM_MAX_LINE_LENGTH];
    for (uint64_t k = 0; k < count; k++) {
      if (!read_line(f, line, sizeof(line), fn, "events"))
        fail(fn, "expected %llu events, the file ends after %llu",
             (unsigned long long)h.nevents, (unsigned long long)k);
      unsigned long long ev = k + 1;
      char* p = line;
      unsigned long long row, col, time;
      if (!parse_uint(p, row) || !parse_uint(p, col))
        fail(fn, "event %llu: expected 'row col op time%s'", ev, h.pattern ? "" : " value");
      if (row < 1 || row > h.nrows || col < 1 || col > h.ncols)
        fail(fn, "event %llu: index (%llu, %llu) outside the %llu x %llu matrix", ev, row, col,
             (unsigned long long)h.nrows, (unsigned long long)h.ncols);

      while (isspace((unsigned char)*p)) ++p;
      char* end;
      long op = strtol(p, &end, 10);
      if (end == p || (op != 1 && op != -1))
        fail(fn, "event %llu: op must be +1 or -1", ev);
      p = end;

      if (!parse_uint(p, time))
        fail(fn, "event %llu: missing or invalid timestamp", ev);
      if (time > std::numeric_limits<uint32_t>::max())
        fail(fn, "event %llu: timestamp %llu does not fit in 32 bits", ev, time);

      RawEvent<IT, VT> e;
      e.row = static_cast<IT>(row - 1);
      e.col = static_cast<IT>(col - 1);
      e.op = (int8_t)op;
      e.time = (uint32_t)time;
      e.pos = k;
      e.val = static_cast<VT>(0);

      if (!h.pattern) {
        while (isspace((unsigned char)*p)) ++p;
        if (*p == '\0') fail(fn, "event %llu: missing value", ev);
        if (h.integer) {
          errno = 0;
          long long v = strtoll(p, &end, 10);
          if (end == p || errno == ERANGE) fail(fn, "event %llu: invalid integer value", ev);
          e.val = static_cast<VT>(v);
        } else {
          double v = strtod(p, &end);
          if (end == p) fail(fn, "event %llu: invalid value", ev);
          e.val = static_cast<VT>(v);
        }
        p = end;
      }

      while (isspace((unsigned char)*p)) ++p;
      if (*p != '\0') fail(fn, "event %llu: too many fields", ev);

      check_triangle(h, e, fn);
      check_event(h, e, fn);
      out.push_back(e);
    }
  }

  template<typename IT, typename VT>
  static void read_binary_events(FILE* f, const Header& h, uint64_t first, uint64_t count,
                                 std::vector<RawEvent<IT, VT>>& out, FailFn fn) {
    size_t rs = record_size(h);
    if (fseek(f, h.data_offset + (long)(first * rs), SEEK_SET) != 0)
      fail(fn, "cannot seek to event %llu", (unsigned long long)first + 1);

    const uint64_t chunk = 1 << 20;
    std::vector<unsigned char> buf;
    for (uint64_t done = 0; done < count; ) {
      uint64_t n = std::min(chunk, count - done);
      buf.resize(n * rs);
      if (fread(buf.data(), 1, buf.size(), f) != buf.size())
        fail(fn, "cannot read events %llu..%llu", (unsigned long long)(first + done + 1),
             (unsigned long long)(first + done + n));
      const unsigned char* p = buf.data();
      for (uint64_t k = 0; k < n; k++) {
        uint64_t row = 0, col = 0;
        int8_t op;
        uint32_t time;
        memcpy(&row, p, h.idx_bytes); p += h.idx_bytes;
        memcpy(&col, p, h.idx_bytes); p += h.idx_bytes;
        memcpy(&op, p, 1);            p += 1;
        memcpy(&time, p, 4);          p += 4;

        unsigned long long ev = first + done + k + 1;
        if (row >= h.nrows || col >= h.ncols)
          fail(fn, "event %llu: index (%llu, %llu) outside the %llu x %llu matrix", ev,
               (unsigned long long)row + 1, (unsigned long long)col + 1,
               (unsigned long long)h.nrows, (unsigned long long)h.ncols);
        if (op != 1 && op != -1)
          fail(fn, "event %llu: op must be +1 or -1, found %d", ev, (int)op);

        RawEvent<IT, VT> e;
        e.row = static_cast<IT>(row);
        e.col = static_cast<IT>(col);
        e.op = op;
        e.time = time;
        e.pos = ev - 1;
        e.val = static_cast<VT>(0);
        if (!h.pattern) {
          if (h.val_bytes == 4) { float v;  memcpy(&v, p, 4); e.val = static_cast<VT>(v); }
          else                  { double v; memcpy(&v, p, 8); e.val = static_cast<VT>(v); }
          p += h.val_bytes;
        }
        check_triangle(h, e, fn);
        check_event(h, e, fn);
        out.push_back(e);
      }
      done += n;
    }
  }

  template<typename IT, typename VT>
  void read_events(FILE* f, const Header& h, uint64_t first, uint64_t count,
                   std::vector<RawEvent<IT, VT>>& out, FailFn fn) {
    // Indices must fit in IT
    uint64_t maxdim = std::max(h.nrows, h.ncols);
    if (maxdim - 1 > static_cast<uint64_t>(std::numeric_limits<IT>::max()))
      fail(fn, "a %llu x %llu matrix does not fit the index type (%zu bytes)",
           (unsigned long long)h.nrows, (unsigned long long)h.ncols, sizeof(IT));
    if (first + count > h.nevents)
      fail(fn, "BUG: reading events beyond the end of the file");

    out.reserve(out.size() + count);
    if (h.binary) {
      read_binary_events(f, h, first, count, out, fn);
    } else {
      if (first != 0) fail(fn, "BUG: text files can only be read from the first event");
      read_text_events(f, h, count, out, fn);
    }
  }

  template<typename IT, typename VT>
  void write_events(FILE* f, const Header& h, const std::vector<RawEvent<IT, VT>>& events) {
    for (const auto& e : events) {
      if (h.binary) {
        uint64_t row = static_cast<uint64_t>(e.row), col = static_cast<uint64_t>(e.col);
        fwrite(&row, h.idx_bytes, 1, f); // little-endian, as for .bmtx
        fwrite(&col, h.idx_bytes, 1, f);
        fwrite(&e.op, 1, 1, f);
        fwrite(&e.time, 4, 1, f);
        if (!h.pattern) {
          if (h.val_bytes == 4) { float v = static_cast<float>(e.val);   fwrite(&v, 4, 1, f); }
          else                  { double v = static_cast<double>(e.val); fwrite(&v, 8, 1, f); }
        }
      } else {
        fprintf(f, "%llu %llu %+d %u", (unsigned long long)e.row + 1, (unsigned long long)e.col + 1,
                (int)e.op, e.time);
        if (!h.pattern) {
          if (h.integer) fprintf(f, " %lld", (long long)e.val);
          else           fprintf(f, " %.17g", (double)e.val);
        }
        fprintf(f, "\n");
      }
    }
  }

  template<typename IT, typename VT>
  void mirror_symmetric(std::vector<RawEvent<IT, VT>>& events) {
    size_t n = events.size();
    for (size_t i = 0; i < n; i++) {
      if (events[i].row == events[i].col) continue;
      RawEvent<IT, VT> m = events[i];
      std::swap(m.row, m.col);
      events.push_back(m);
    }
  }

  /********************* Checks and net events ***************************/

  template<typename IT, typename VT>
  void combine_and_check(std::vector<RawEvent<IT, VT>>& events, bool pattern, FailFn fn,
                         std::vector<mmio::Triple<IT, VT>>& base,
                         std::vector<NetEvent<IT, VT>>& net) {
    // Each edge's history becomes contiguous and in time order
    std::sort(events.begin(), events.end(), [](const RawEvent<IT, VT>& a, const RawEvent<IT, VT>& b) {
      if (a.row != b.row)   return a.row < b.row;
      if (a.col != b.col)   return a.col < b.col;
      if (a.time != b.time) return a.time < b.time;
      return a.pos < b.pos;
    });

    base.clear();
    net.clear();
    const size_t n = events.size();
    size_t i = 0;
    while (i < n) {
      const IT r = events[i].row, c = events[i].col;
      int state = 0;                       // pattern: 0 missing, 1 present
      VT value = static_cast<VT>(0);       // valued: 0 = missing

      while (i < n && events[i].row == r && events[i].col == c) {
        const uint32_t t = events[i].time;
        size_t j = i;
        long long pnet = 0;
        VT vnet = static_cast<VT>(0);
        while (j < n && events[j].row == r && events[j].col == c && events[j].time == t) {
          if (t == 0 && events[j].op < 0)
            fail(fn, "event %llu: deletion of edge (%llu, %llu) at timestamp 0 (all timestamp 0 events must be +1)",
                 (unsigned long long)events[j].pos + 1, (unsigned long long)r + 1, (unsigned long long)c + 1);
          pnet += events[j].op;
          if (!pattern) vnet += events[j].op > 0 ? events[j].val : -events[j].val;
          j++;
        }

        Kind kind;
        VT change = static_cast<VT>(0);
        bool emit = false;
        if (pattern) {
          if (pnet != 0) {
            long long next = state + pnet;
            if (next != 0 && next != 1) {
              if (pnet > 0)
                fail(fn, "edge (%llu, %llu) is inserted at timestamp %u while it already exists "
                         "(events from %llu, %zu at this timestamp)",
                     (unsigned long long)r + 1, (unsigned long long)c + 1, t,
                     (unsigned long long)events[i].pos + 1, j - i);
              else
                fail(fn, "edge (%llu, %llu) is deleted at timestamp %u while it does not exist "
                         "(events from %llu, %zu at this timestamp)",
                     (unsigned long long)r + 1, (unsigned long long)c + 1, t,
                     (unsigned long long)events[i].pos + 1, j - i);
            }
            kind = next == 1 ? Kind::Insert : Kind::Delete;
            state = (int)next;
            emit = true;
          }
        } else if (vnet != static_cast<VT>(0)) {
          VT old = value, next = value + vnet;
          if (old == static_cast<VT>(0))       { kind = Kind::Insert; change = next; }
          else if (next == static_cast<VT>(0)) { kind = Kind::Delete; change = -old; }
          else                                 { kind = Kind::Update; change = vnet; }
          value = next;
          emit = true;
        }

        if (t == 0) {
          bool present = pattern ? state == 1 : value != static_cast<VT>(0);
          if (present) base.push_back({r, c, pattern ? static_cast<VT>(1) : value});
        } else if (emit) {
          net.push_back({r, c, t, kind, change});
        }
        i = j;
      }
    }

    std::vector<RawEvent<IT, VT>>().swap(events);
  }

  template<typename IT, typename VT>
  std::vector<uint32_t> distinct_times(const std::vector<NetEvent<IT, VT>>& net) {
    std::vector<uint32_t> times;
    times.reserve(net.size());
    for (const auto& e : net) times.push_back(e.time);
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    return times;
  }

  template<typename T>
  static T* alloc_array(size_t n) {
    return (T*)malloc(std::max<size_t>(n, 1) * sizeof(T));
  }

  template<typename IT, typename VT>
  EventArray<IT, VT>* build_event_array(IT nrows, IT ncols, bool pattern,
                                        std::vector<NetEvent<IT, VT>>& net,
                                        const std::vector<uint32_t>* all_times) {
    std::sort(net.begin(), net.end(), [](const NetEvent<IT, VT>& a, const NetEvent<IT, VT>& b) {
      if (a.time != b.time) return a.time < b.time;
      if (a.row != b.row)   return a.row < b.row;
      return a.col < b.col;
    });
    std::vector<uint32_t> times = all_times ? *all_times : distinct_times(net);

    EventArray<IT, VT>* ev = (EventArray<IT, VT>*)malloc(sizeof(EventArray<IT, VT>));
    ev->nrows = nrows;
    ev->ncols = ncols;
    ev->nsteps = (uint32_t)times.size();
    ev->nevents = net.size();
    ev->position = 0;
    ev->times = alloc_array<uint32_t>(times.size());
    ev->step_ptr = alloc_array<size_t>(times.size() + 1);
    ev->row = alloc_array<IT>(net.size());
    ev->col = alloc_array<IT>(net.size());
    ev->kind = alloc_array<Kind>(net.size());
    ev->val = pattern ? NULL : alloc_array<VT>(net.size());

    size_t k = 0;
    for (size_t s = 0; s < times.size(); s++) {
      ev->times[s] = times[s];
      ev->step_ptr[s] = k;
      while (k < net.size() && net[k].time == times[s]) {
        ev->row[k] = net[k].row;
        ev->col[k] = net[k].col;
        ev->kind[k] = net[k].kind;
        if (ev->val) ev->val[k] = net[k].val;
        k++;
      }
    }
    ev->step_ptr[times.size()] = k;
    if (k != net.size()) {
      fprintf(stderr, "dmmio dynamic: BUG: a timestamp is missing from the step list\n");
      std::abort();
    }
    std::vector<NetEvent<IT, VT>>().swap(net);
    return ev;
  }

  /********************* Base builders ***************************/

  template<typename IT, typename VT>
  mmio::COO<IT, VT>* build_coo(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern) {
    mmio::COO<IT, VT>* coo = mmio::COO_create<IT, VT>(nrows, ncols, static_cast<IT>(base.size()), !pattern);
    for (size_t k = 0; k < base.size(); k++) {
      coo->row[k] = base[k].row;
      coo->col[k] = base[k].col;
      if (coo->val) coo->val[k] = base[k].val;
    }
    return coo;
  }

  // Fills ptr/idx/val of a row-major compressed structure
  template<typename IT, typename VT>
  static void fill_row_major(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT* ptr, IT* idx, VT* val) {
    for (IT r = 0; r <= nrows; r++) ptr[r] = 0;
    for (const auto& t : base) ptr[t.row + 1]++;
    for (IT r = 0; r < nrows; r++) ptr[r + 1] += ptr[r];
    for (size_t k = 0; k < base.size(); k++) {
      idx[k] = base[k].col;
      if (val) val[k] = base[k].val;
    }
  }

  template<typename IT, typename VT>
  mmio::CSR<IT, VT>* build_csr(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern) {
    mmio::CSR<IT, VT>* csr = mmio::CSR_create<IT, VT>(nrows, ncols, static_cast<IT>(base.size()), !pattern);
    fill_row_major(base, nrows, csr->row_ptr, csr->col_idx, csr->val);
    return csr;
  }

  template<typename IT, typename VT>
  mmio::CSC<IT, VT>* build_csc(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern) {
    mmio::COO<IT, VT>* coo = build_coo(base, nrows, ncols, pattern);
    mmio::CSC<IT, VT>* csc = mmio::COO2CSC(coo);
    mmio::COO_destroy(&coo);
    return csc;
  }

  template<typename IT, typename VT>
  mmio::CSX<IT, VT>* build_csx(const std::vector<mmio::Triple<IT, VT>>& base, IT nrows, IT ncols, bool pattern, mmio::MajorDim dim) {
    if (dim == mmio::MajorDim::ROWS) {
      mmio::CSX<IT, VT>* csx = mmio::CSX_create<IT, VT>(nrows, ncols, static_cast<IT>(base.size()), !pattern, dim);
      fill_row_major(base, nrows, csx->ptr_vec, csx->idx_vec, csx->val);
      return csx;
    }
    // Column major: take over the arrays of a CSC
    mmio::CSC<IT, VT>* csc = build_csc(base, nrows, ncols, pattern);
    mmio::CSX<IT, VT>* csx = mmio::CSX_create<IT, VT>(nrows, ncols, csc->nnz, dim, csc->col_ptr, csc->row_idx, csc->val);
    free(csc);
    return csx;
  }

} // namespace mmio::dynamic::io

// Value types must be signed: changes can be negative
#define DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(IT, VT) \
  template void mmio::dynamic::io::read_events(FILE*, const Header&, uint64_t, uint64_t, std::vector<RawEvent<IT, VT>>&, FailFn); \
  template void mmio::dynamic::io::write_events(FILE*, const Header&, const std::vector<RawEvent<IT, VT>>&); \
  template void mmio::dynamic::io::mirror_symmetric(std::vector<RawEvent<IT, VT>>&); \
  template void mmio::dynamic::io::combine_and_check(std::vector<RawEvent<IT, VT>>&, bool, FailFn, std::vector<mmio::Triple<IT, VT>>&, std::vector<NetEvent<IT, VT>>&); \
  template std::vector<uint32_t> mmio::dynamic::io::distinct_times(const std::vector<NetEvent<IT, VT>>&); \
  template mmio::dynamic::EventArray<IT, VT>* mmio::dynamic::io::build_event_array(IT, IT, bool, std::vector<NetEvent<IT, VT>>&, const std::vector<uint32_t>*); \
  template mmio::COO<IT, VT>* mmio::dynamic::io::build_coo(const std::vector<mmio::Triple<IT, VT>>&, IT, IT, bool); \
  template mmio::CSR<IT, VT>* mmio::dynamic::io::build_csr(const std::vector<mmio::Triple<IT, VT>>&, IT, IT, bool); \
  template mmio::CSC<IT, VT>* mmio::dynamic::io::build_csc(const std::vector<mmio::Triple<IT, VT>>&, IT, IT, bool); \
  template mmio::CSX<IT, VT>* mmio::dynamic::io::build_csx(const std::vector<mmio::Triple<IT, VT>>&, IT, IT, bool, mmio::MajorDim);

using mmio::dynamic::io::Header;
using mmio::dynamic::io::RawEvent;
using mmio::dynamic::io::NetEvent;
using mmio::dynamic::io::FailFn;

DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(uint32_t, float)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(uint32_t, double)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(uint64_t, float)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(uint64_t, double)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(int, float)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(int, double)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(int64_t, float)
DYNAMIC_DIO_EXPLICIT_TEMPLATE_INST(int64_t, double)
