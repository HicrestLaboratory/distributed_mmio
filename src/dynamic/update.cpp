#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <vector>

#include "../../include/dynamic/update.h"

namespace mmio::dynamic {

  namespace {

    [[noreturn]] void mismatch(const char* what, unsigned long long r, unsigned long long c, const char* msg) {
      fprintf(stderr, "dmmio dynamic: update(%s): edge (%llu, %llu) %s. "
                      "The base and the event array position are out of sync.\n", what, r + 1, c + 1, msg);
      fflush(stderr);
      std::abort();
    }

    // The effect of event `e` in the requested direction
    template<typename IT, typename VT>
    void effect(const StepView<IT, VT>& step, size_t e, Direction dir, Kind& kind, VT& val) {
      kind = step.kind[e];
      val = step.val ? step.val[e] : static_cast<VT>(1);
      if (dir == Direction::Backward) {
        if (kind == Kind::Insert)      kind = Kind::Delete;
        else if (kind == Kind::Delete) kind = Kind::Insert;
        val = -val;
      }
    }

    template<typename IT>
    bool outside(IT v, IT n) {
      if constexpr (std::is_signed_v<IT>) { if (v < 0) return true; }
      return v >= n;
    }

    // Event order by (major, minor); `col_major` swaps the roles of rows and columns.
    // Also checks indices and that no edge appears twice.
    template<typename IT, typename VT>
    std::vector<size_t> event_order(const StepView<IT, VT>& step, bool col_major, IT nrows, IT ncols, const char* what) {
      const IT* major = col_major ? step.col : step.row;
      const IT* minor = col_major ? step.row : step.col;
      std::vector<size_t> ord(step.count);
      std::iota(ord.begin(), ord.end(), 0);
      auto less = [&](size_t a, size_t b) {
        return major[a] != major[b] ? major[a] < major[b] : minor[a] < minor[b];
      };
      if (!std::is_sorted(ord.begin(), ord.end(), less)) std::sort(ord.begin(), ord.end(), less);
      for (size_t k = 0; k < ord.size(); k++) {
        size_t e = ord[k];
        if (outside(step.row[e], nrows) || outside(step.col[e], ncols))
          mismatch(what, step.row[e], step.col[e], "is outside the matrix");
        if (k > 0 && !less(ord[k - 1], e))
          mismatch(what, step.row[e], step.col[e], "appears twice in the same step");
      }
      return ord;
    }

    template<typename T>
    T* to_malloc(const std::vector<T>& v) {
      T* p = (T*)malloc(std::max<size_t>(v.size(), 1) * sizeof(T));
      if (!v.empty()) memcpy(p, v.data(), v.size() * sizeof(T));
      return p;
    }

    // Merges the entries of one major index (a row, or a column) with its events
    template<typename IT, typename VT>
    void merge_line(const IT* bminor, const VT* bval, size_t bcount,
                    const StepView<IT, VT>& step, const size_t* ord, size_t ecount,
                    const IT* eminor, Direction dir, bool has_val, IT major, bool col_major,
                    std::vector<IT>& out_minor, std::vector<VT>& out_val, const char* what) {
      size_t i = 0, k = 0;
      auto name = [&](IT minor, unsigned long long& r, unsigned long long& c) {
        r = col_major ? minor : major;
        c = col_major ? major : minor;
      };
      while (i < bcount || k < ecount) {
        if (k == ecount || (i < bcount && bminor[i] < eminor[ord[k]])) {
          out_minor.push_back(bminor[i]);
          if (has_val) out_val.push_back(bval[i]);
          i++;
          continue;
        }
        size_t e = ord[k];
        Kind kind; VT val;
        effect(step, e, dir, kind, val);
        unsigned long long r, c;
        name(eminor[e], r, c);
        if (i == bcount || eminor[e] < bminor[i]) {
          // The edge is missing
          if (kind != Kind::Insert) mismatch(what, r, c, kind == Kind::Delete ? "is deleted but missing" : "is updated but missing");
          out_minor.push_back(eminor[e]);
          if (has_val) out_val.push_back(val);
        } else {
          // The edge is present
          if (kind == Kind::Insert) mismatch(what, r, c, "is inserted but already present");
          if (kind == Kind::Update) {
            out_minor.push_back(bminor[i]);
            if (has_val) out_val.push_back(bval[i] + val);
          }
          i++;
        }
        k++;
      }
    }

    // Merge for compressed structures (CSR, CSC, CSX)
    template<typename IT, typename VT>
    void merge_compressed(IT nmajor, const IT* ptr, const IT* idx, const VT* val,
                          const StepView<IT, VT>& step, Direction dir, bool col_major, IT nrows, IT ncols,
                          std::vector<IT>& out_ptr, std::vector<IT>& out_idx, std::vector<VT>& out_val, const char* what) {
      std::vector<size_t> ord = event_order(step, col_major, nrows, ncols, what);
      const IT* emajor = col_major ? step.col : step.row;
      const IT* eminor = col_major ? step.row : step.col;
      bool has_val = val != NULL;
      out_ptr.assign((size_t)nmajor + 1, 0);
      out_idx.reserve((size_t)ptr[nmajor] + step.count);
      if (has_val) out_val.reserve((size_t)ptr[nmajor] + step.count);

      size_t k = 0;
      for (IT m = 0; m < nmajor; m++) {
        out_ptr[m] = static_cast<IT>(out_idx.size());
        size_t k_end = k;
        while (k_end < ord.size() && emajor[ord[k_end]] == m) k_end++;
        merge_line(idx + ptr[m], has_val ? val + ptr[m] : nullptr, (size_t)(ptr[m + 1] - ptr[m]),
                   step, ord.data() + k, k_end - k, eminor, dir, has_val, m, col_major,
                   out_idx, out_val, what);
        k = k_end;
      }
      out_ptr[nmajor] = static_cast<IT>(out_idx.size());
    }

  } // namespace

  template<typename IT, typename VT>
  void update(mmio::COO<IT, VT>* base, StepView<IT, VT> step, Direction dir) {
    std::vector<size_t> ord = event_order(step, false, base->nrows, base->ncols, "COO");
    bool has_val = base->val != NULL;
    std::vector<IT> row, col;
    std::vector<VT> val;
    row.reserve((size_t)base->nnz + step.count);
    col.reserve((size_t)base->nnz + step.count);
    if (has_val) val.reserve((size_t)base->nnz + step.count);

    // Two-pointer merge over (row, col); the base is sorted by (row, col)
    size_t i = 0, k = 0, n = (size_t)base->nnz;
    auto base_less = [&](size_t a, size_t e) {
      return base->row[a] != step.row[e] ? base->row[a] < step.row[e] : base->col[a] < step.col[e];
    };
    while (i < n || k < ord.size()) {
      if (i > 0 && i < n && (base->row[i] < base->row[i - 1] ||
          (base->row[i] == base->row[i - 1] && base->col[i] <= base->col[i - 1]))) {
        fprintf(stderr, "dmmio dynamic: update(COO): the base must be sorted by (row, col) without duplicates\n");
        std::abort();
      }
      if (k == ord.size() || (i < n && base_less(i, ord[k]))) {
        row.push_back(base->row[i]);
        col.push_back(base->col[i]);
        if (has_val) val.push_back(base->val[i]);
        i++;
        continue;
      }
      size_t e = ord[k];
      Kind kind; VT v;
      effect(step, e, dir, kind, v);
      bool present = i < n && base->row[i] == step.row[e] && base->col[i] == step.col[e];
      if (!present) {
        if (kind != Kind::Insert) mismatch("COO", step.row[e], step.col[e], kind == Kind::Delete ? "is deleted but missing" : "is updated but missing");
        row.push_back(step.row[e]);
        col.push_back(step.col[e]);
        if (has_val) val.push_back(v);
      } else {
        if (kind == Kind::Insert) mismatch("COO", step.row[e], step.col[e], "is inserted but already present");
        if (kind == Kind::Update) {
          row.push_back(base->row[i]);
          col.push_back(base->col[i]);
          if (has_val) val.push_back(base->val[i] + v);
        }
        i++;
      }
      k++;
    }

    free(base->row); free(base->col); free(base->val);
    base->row = to_malloc(row);
    base->col = to_malloc(col);
    base->val = has_val ? to_malloc(val) : NULL;
    base->nnz = static_cast<IT>(row.size());
  }

  template<typename IT, typename VT>
  void update(mmio::CSR<IT, VT>* base, StepView<IT, VT> step, Direction dir) {
    std::vector<IT> ptr, idx;
    std::vector<VT> val;
    merge_compressed(base->nrows, base->row_ptr, base->col_idx, base->val, step, dir, false,
                     base->nrows, base->ncols, ptr, idx, val, "CSR");
    bool has_val = base->val != NULL;
    free(base->row_ptr); free(base->col_idx); free(base->val);
    base->row_ptr = to_malloc(ptr);
    base->col_idx = to_malloc(idx);
    base->val = has_val ? to_malloc(val) : NULL;
    base->nnz = static_cast<IT>(idx.size());
  }

  template<typename IT, typename VT>
  void update(mmio::CSC<IT, VT>* base, StepView<IT, VT> step, Direction dir) {
    std::vector<IT> ptr, idx;
    std::vector<VT> val;
    merge_compressed(base->ncols, base->col_ptr, base->row_idx, base->val, step, dir, true,
                     base->nrows, base->ncols, ptr, idx, val, "CSC");
    bool has_val = base->val != NULL;
    free(base->col_ptr); free(base->row_idx); free(base->val);
    base->col_ptr = to_malloc(ptr);
    base->row_idx = to_malloc(idx);
    base->val = has_val ? to_malloc(val) : NULL;
    base->nnz = static_cast<IT>(idx.size());
  }

  template<typename IT, typename VT>
  void update(mmio::CSX<IT, VT>* base, StepView<IT, VT> step, Direction dir) {
    bool col_major = base->majordim == mmio::MajorDim::COLS;
    IT nmajor = col_major ? base->ncols : base->nrows;
    std::vector<IT> ptr, idx;
    std::vector<VT> val;
    merge_compressed(nmajor, base->ptr_vec, base->idx_vec, base->val, step, dir, col_major,
                     base->nrows, base->ncols, ptr, idx, val, "CSX");
    bool has_val = base->val != NULL;
    IT nnz = static_cast<IT>(idx.size());

    if (base->contig) {
      // Single buffer: rebuild it with the same layout
      if (!has_val) { fprintf(stderr, "dmmio dynamic: update(CSX): contiguous CSX without values is not supported\n"); std::abort(); }
      size_t size = mmio::CSX_buf_size<IT, VT>(base->nrows, base->ncols, nnz, base->majordim);
      char* buf = (char*)malloc(size);
      IT *p, *x; VT *v;
      mmio::CSX_get_ptrs<IT, VT>(base->nrows, base->ncols, nnz, buf, &p, &x, &v);
      memcpy(p, ptr.data(), ptr.size() * sizeof(IT));
      if (nnz > 0) {
        memcpy(x, idx.data(), idx.size() * sizeof(IT));
        memcpy(v, val.data(), val.size() * sizeof(VT));
      }
      free(base->buf);
      base->buf = buf;
      base->buf_size = size;
      base->ptr_vec = p; base->idx_vec = x; base->val = v;
    } else {
      free(base->ptr_vec); free(base->idx_vec); free(base->val);
      base->ptr_vec = to_malloc(ptr);
      base->idx_vec = to_malloc(idx);
      base->val = has_val ? to_malloc(val) : NULL;
    }
    base->nnz = nnz;
  }

} // namespace mmio::dynamic

#define DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(IT, VT) \
  template void mmio::dynamic::update(mmio::COO<IT, VT>*, StepView<IT, VT>, Direction); \
  template void mmio::dynamic::update(mmio::CSR<IT, VT>*, StepView<IT, VT>, Direction); \
  template void mmio::dynamic::update(mmio::CSC<IT, VT>*, StepView<IT, VT>, Direction); \
  template void mmio::dynamic::update(mmio::CSX<IT, VT>*, StepView<IT, VT>, Direction);

using mmio::dynamic::StepView;
using mmio::dynamic::Direction;

DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(uint32_t, float)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(uint32_t, double)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(uint64_t, float)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(uint64_t, double)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(int, float)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(int, double)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(int64_t, float)
DYNAMIC_UPDATE_EXPLICIT_TEMPLATE_INST(int64_t, double)
