// Shared helpers for the dynamic tests: a random generator of valid dynamic
// matrices and an independent reference (a plain replay of the raw events).
#ifndef __DYNAMIC_TEST_COMMON_H__
#define __DYNAMIC_TEST_COMMON_H__

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <mmio/mmio.h>
#include <mmio/io.h>
#include <dynamic/dio.h>
#include <dynamic/events.h>

namespace dtest {

  using Edge = std::pair<uint64_t, uint64_t>;
  using State = std::map<Edge, double>;            // present edges -> value (1 for pattern)
  using Raw = mmio::dynamic::io::RawEvent<uint64_t, double>;

  static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { dtest::failures++; fprintf(stderr, "CHECK failed (%s:%d): ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

  struct Spec {
    uint64_t nrows, ncols;
    bool pattern, integer, symmetric;
    int ntimes;        // timestamps >= 1
    int edges_per_t;   // edges touched per timestamp
  };

  // Generates a valid event list (in random file order) for the spec
  inline std::vector<Raw> generate(const Spec& s, std::mt19937_64& rng) {
    auto uni = [&](uint64_t a, uint64_t b) { return std::uniform_int_distribution<uint64_t>(a, b)(rng); };
    auto value = [&]() { double v = (double)uni(1, 9); return uni(0, 1) ? v : -v; };
    auto pick_edge = [&]() {
      uint64_t r = uni(0, s.nrows - 1), c = uni(0, s.ncols - 1);
      if (s.symmetric && r < c) std::swap(r, c);
      return Edge(r, c);
    };

    // Timestamps with gaps
    std::set<uint32_t> ts;
    while ((int)ts.size() < s.ntimes) ts.insert((uint32_t)uni(1, 3 * s.ntimes + 2));
    std::vector<uint32_t> times(ts.begin(), ts.end());
    times.insert(times.begin(), 0);

    std::vector<Raw> out;
    std::map<Edge, int> present;     // pattern state
    auto push = [&](Edge e, int op, uint32_t t, double v) {
      Raw r; r.row = e.first; r.col = e.second; r.op = (int8_t)op; r.time = t; r.pos = 0; r.val = s.pattern ? 0 : v;
      out.push_back(r);
    };

    for (uint32_t t : times) {
      std::set<Edge> touched;
      int n = t == 0 ? 2 * s.edges_per_t : s.edges_per_t;
      for (int k = 0; k < n; k++) {
        Edge e = pick_edge();
        if (!touched.insert(e).second) continue;   // one group of events per edge and timestamp
        if (s.pattern) {
          int st = present[e];
          if (t == 0) { push(e, +1, t, 0); present[e] = 1; continue; }
          int net = uni(0, 3) == 0 ? 0 : (st ? -1 : +1);
          std::vector<int> ops;
          if (net) ops.push_back(net);
          for (uint64_t p = uni(0, 2); p > 0; p--) { ops.push_back(+1); ops.push_back(-1); }
          if (ops.empty()) continue;
          // The order inside a timestamp does not matter, only the net effect
          std::shuffle(ops.begin(), ops.end(), rng);
          for (int op : ops) push(e, op, t, 0);
          present[e] = st + net;
        } else {
          uint64_t m = uni(1, 3);
          for (uint64_t q = 0; q < m; q++) push(e, t == 0 ? +1 : (uni(0, 1) ? +1 : -1), t, value());
          // Sometimes cancel the whole group exactly
          if (t > 0 && uni(0, 5) == 0) {
            double sum = 0;
            for (size_t q = out.size() - m; q < out.size(); q++) sum += out[q].op * out[q].val;
            if (sum != 0) push(e, sum > 0 ? -1 : +1, t, std::abs(sum));
          }
        }
      }
    }

    std::shuffle(out.begin(), out.end(), rng);
    for (size_t i = 0; i < out.size(); i++) out[i].pos = i;
    return out;
  }

  // Reference: state after applying every event with time <= t
  inline State replay(const std::vector<Raw>& events, bool pattern, bool symmetric, uint32_t t) {
    std::map<Edge, double> sum;
    for (const auto& e : events) {
      if (e.time > t) continue;
      double d = pattern ? e.op : e.op * e.val;
      sum[{e.row, e.col}] += d;
      if (symmetric && e.row != e.col) sum[{e.col, e.row}] += d;
    }
    State s;
    for (auto& [k, v] : sum) if (v != 0) s[k] = pattern ? 1 : v;
    return s;
  }

  // Timestamps >= 1 at which the reference state changes
  inline std::vector<uint32_t> changing_times(const std::vector<Raw>& events, bool pattern, bool symmetric) {
    std::set<uint32_t> ts;
    for (const auto& e : events) if (e.time > 0) ts.insert(e.time);
    std::vector<uint32_t> out;
    State prev = replay(events, pattern, symmetric, 0);
    for (uint32_t t : ts) {
      State cur = replay(events, pattern, symmetric, t);
      if (cur != prev) out.push_back(t);
      prev = std::move(cur);
    }
    return out;
  }

  inline void write_file(const std::string& name, const Spec& s, const std::vector<Raw>& events, bool binary) {
    mmio::dynamic::io::Header h;
    h.nrows = s.nrows; h.ncols = s.ncols; h.nevents = events.size();
    h.binary = binary; h.pattern = s.pattern; h.integer = s.integer; h.symmetric = s.symmetric;
    h.comments = "% generated by the dynamic tests\n";
    if (binary) {
      h.idx_bytes = (uint8_t)mmio::io::required_bytes(std::max(s.nrows, s.ncols));
      h.val_bytes = s.pattern ? 0 : 8;
    }
    FILE* f = fopen(name.c_str(), binary ? "wb" : "w");
    if (!f) { perror(name.c_str()); exit(EXIT_FAILURE); }
    mmio::dynamic::io::write_header(f, h);
    mmio::dynamic::io::write_events(f, h, events);
    fclose(f);
  }

  // Entries of each base format, as a State
  template<typename IT, typename VT>
  State to_state(const mmio::COO<IT, VT>* a) {
    State s;
    for (IT k = 0; k < a->nnz; k++) {
      if (k > 0) CHECK(std::make_pair(a->row[k - 1], a->col[k - 1]) < std::make_pair(a->row[k], a->col[k]), "COO not sorted at %lld", (long long)k);
      s[{(uint64_t)a->row[k], (uint64_t)a->col[k]}] = a->val ? (double)a->val[k] : 1.0;
    }
    return s;
  }

  template<typename IT, typename VT>
  State compressed_state(IT nmajor, const IT* ptr, const IT* idx, const VT* val, bool col_major) {
    State s;
    for (IT m = 0; m < nmajor; m++)
      for (IT k = ptr[m]; k < ptr[m + 1]; k++) {
        if (k > ptr[m]) CHECK(idx[k - 1] < idx[k], "compressed line %lld not sorted", (long long)m);
        uint64_t r = col_major ? idx[k] : m, c = col_major ? m : idx[k];
        s[{r, c}] = val ? (double)val[k] : 1.0;
      }
    return s;
  }

  template<typename IT, typename VT> State to_state(const mmio::CSR<IT, VT>* a) { return compressed_state(a->nrows, a->row_ptr, a->col_idx, a->val, false); }
  template<typename IT, typename VT> State to_state(const mmio::CSC<IT, VT>* a) { return compressed_state(a->ncols, a->col_ptr, a->row_idx, a->val, true); }
  template<typename IT, typename VT> State to_state(const mmio::CSX<IT, VT>* a) {
    bool cm = a->majordim == mmio::MajorDim::COLS;
    return compressed_state(cm ? a->ncols : a->nrows, a->ptr_vec, a->idx_vec, a->val, cm);
  }

  template<typename IT, typename VT> void free_base(mmio::COO<IT, VT>* a) { mmio::COO_destroy(&a); }
  template<typename IT, typename VT> void free_base(mmio::CSR<IT, VT>* a) { mmio::CSR_destroy(&a); }
  template<typename IT, typename VT> void free_base(mmio::CSC<IT, VT>* a) { mmio::CSC_destroy(&a); }
  template<typename IT, typename VT> void free_base(mmio::CSX<IT, VT>* a) { mmio::CSX_destroy(&a); }

} // namespace dtest

#endif
