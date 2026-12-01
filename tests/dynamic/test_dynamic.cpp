// Local tests of the dynamic matrices.
//
//   test_dynamic random <seed> <outdir>   generate random files, check everything
//   test_dynamic read <file>              read a file and walk all steps (used for error cases)

#include <cstring>
#include <dynamic/dynamic.h>

#include "common.h"

using namespace mmio::dynamic;
using dtest::State;

template<typename IT, typename VT>
static void check_event_array(const EventArray<IT, VT>* ev, const std::vector<uint32_t>& times, bool pattern, const char* name) {
  CHECK(ev->nsteps == times.size(), "%s: %u steps, expected %zu", name, ev->nsteps, times.size());
  for (uint32_t s = 0; s < std::min<size_t>(ev->nsteps, times.size()); s++)
    CHECK(ev->times[s] == times[s], "%s: step %u has time %u, expected %u", name, s, ev->times[s], times[s]);
  CHECK(ev->step_ptr[0] == 0 && ev->step_ptr[ev->nsteps] == ev->nevents, "%s: bad step_ptr bounds", name);
  CHECK((ev->val == nullptr) == pattern, "%s: val must be NULL exactly for pattern matrices", name);
  for (uint32_t s = 0; s < ev->nsteps; s++) {
    CHECK(ev->times[s] > 0, "%s: timestamp 0 in the event array", name);
    for (size_t k = ev->step_ptr[s] + 1; k < ev->step_ptr[s + 1]; k++)
      CHECK(std::make_pair(ev->row[k - 1], ev->col[k - 1]) < std::make_pair(ev->row[k], ev->col[k]),
            "%s: step %u not sorted or with a repeated edge", name, s);
    for (size_t k = ev->step_ptr[s]; k < ev->step_ptr[s + 1]; k++)
      if (pattern) CHECK(ev->kind[k] != Kind::Update, "%s: Update in a pattern matrix", name);
  }
}

template<typename IT, typename VT>
static bool same_events(const EventArray<IT, VT>* a, const EventArray<IT, VT>* b) {
  if (a->nsteps != b->nsteps || a->nevents != b->nevents) return false;
  for (uint32_t s = 0; s < a->nsteps; s++) if (a->times[s] != b->times[s] || a->step_ptr[s] != b->step_ptr[s]) return false;
  for (size_t k = 0; k < a->nevents; k++) {
    if (a->row[k] != b->row[k] || a->col[k] != b->col[k] || a->kind[k] != b->kind[k]) return false;
    if (a->val && a->val[k] != b->val[k]) return false;
  }
  return true;
}

// Walks forward to the end and back to the start, comparing with the reference
template<typename IT, typename VT, typename Base>
static void walk(Base* base, EventArray<IT, VT>* ev, const std::vector<dtest::Raw>& raw,
                 bool pattern, bool symmetric, const char* name) {
  auto expect = [&](const char* when) {
    State ref = dtest::replay(raw, pattern, symmetric, current_time(ev));
    CHECK(dtest::to_state(base) == ref, "%s: wrong base at time %u (%s)", name, current_time(ev), when);
  };
  expect("start");
  while (step_forward(base, ev)) expect("forward");
  CHECK(!has_next(ev), "%s: has_next at the end", name);
  while (step_back(base, ev)) expect("backward");
  CHECK(ev->position == 0 && current_time(ev) == 0, "%s: not back at timestamp 0", name);
  // Manual calls give the same result as the helpers
  if (has_next(ev)) {
    update(base, next_step(ev)); move_forward(ev); expect("manual forward");
    update(base, prev_step(ev), Direction::Backward); move_back(ev); expect("manual backward");
  }
}

template<typename IT, typename VT>
static void check_file(const std::string& file, const std::vector<dtest::Raw>& raw, const dtest::Spec& s) {
  std::vector<uint32_t> times = dtest::changing_times(raw, s.pattern, s.symmetric);
  State base0 = dtest::replay(raw, s.pattern, s.symmetric, 0);
  const char* name = file.c_str();

  mmio::Matrix_Metadata meta;
  mmio::COO<IT, VT>* coo; EventArray<IT, VT>* ev;
  read(name, &coo, &ev, &meta);
  CHECK(meta.is_pattern == s.pattern && meta.is_symmetric == s.symmetric, "%s: wrong metadata", name);
  CHECK(dtest::to_state(coo) == base0, "%s: wrong timestamp 0 base", name);
  check_event_array(ev, times, s.pattern, name);
  walk<IT, VT>(coo, ev, raw, s.pattern, s.symmetric, (file + " COO").c_str());

  // The other formats
  { mmio::CSR<IT, VT>* a; EventArray<IT, VT>* e; read(name, &a, &e);
    CHECK(same_events(ev, e), "%s: CSR read gives other events", name);
    walk<IT, VT>(a, e, raw, s.pattern, s.symmetric, (file + " CSR").c_str()); dtest::free_base(a); EventArray_destroy(&e); }
  { mmio::CSC<IT, VT>* a; EventArray<IT, VT>* e; read(name, &a, &e);
    walk<IT, VT>(a, e, raw, s.pattern, s.symmetric, (file + " CSC").c_str()); dtest::free_base(a); EventArray_destroy(&e); }
  for (auto dim : {mmio::MajorDim::ROWS, mmio::MajorDim::COLS}) {
    mmio::CSX<IT, VT>* a; EventArray<IT, VT>* e; read(name, &a, &e, dim);
    walk<IT, VT>(a, e, raw, s.pattern, s.symmetric, (file + (dim == mmio::MajorDim::ROWS ? " CSX rows" : " CSX cols")).c_str());
    dtest::free_base(a); EventArray_destroy(&e);
  }

  // Separate parts: events only, base only, and freeing the base first
  { EventArray<IT, VT>* e; read_events(name, &e);
    CHECK(same_events(ev, e), "%s: read_events gives other events", name); EventArray_destroy(&e); }
  { mmio::CSR<IT, VT>* a; read(name, &a, (EventArray<IT, VT>**)nullptr);
    CHECK(dtest::to_state(a) == base0, "%s: base-only read", name); dtest::free_base(a); }
  { mmio::COO<IT, VT>* a; EventArray<IT, VT>* e; read(name, &a, &e); dtest::free_base(a);
    while (has_next(e)) move_forward(e);
    CHECK(current_time(e) == (times.empty() ? 0 : times.back()), "%s: events-only walk", name); EventArray_destroy(&e); }

  dtest::free_base(coo);
  EventArray_destroy(&ev);
}

static int run_random(uint64_t seed, const std::string& dir) {
  std::mt19937_64 rng(seed);
  struct Case { const char* name; dtest::Spec spec; };
  std::vector<Case> cases = {
    {"pattern_general",   {13, 13, true,  false, false, 12, 10}},
    {"pattern_symmetric", {17, 17, true,  false, true,  15, 12}},
    {"real_general",      {11, 19, false, false, false, 20, 9}},
    {"real_symmetric",    {16, 16, false, false, true,  12, 10}},
    {"integer_general",   {37, 37, false, true,  false, 25, 30}},
    {"pattern_tall",      {41, 5,  true,  false, false, 10, 8}},
    {"real_one_step",     {4, 4,   false, false, false, 1, 3}},
  };
  for (auto& c : cases) {
    std::vector<dtest::Raw> raw = dtest::generate(c.spec, rng);
    std::string base = dir + "/" + c.name;
    dtest::write_file(base + ".mtxd", c.spec, raw, false);
    dtest::write_file(base + ".bmtxd", c.spec, raw, true);
    for (const char* ext : {".mtxd", ".bmtxd"}) {
      check_file<uint32_t, double>(base + ext, raw, c.spec);
      check_file<int64_t, float>(base + ext, raw, c.spec);
    }
    printf("%-18s %4zu events, %2zu changing steps\n", c.name, raw.size(),
           dtest::changing_times(raw, c.spec.pattern, c.spec.symmetric).size());
  }
  printf(dtest::failures ? "FAILED (%d checks)\n" : "OK\n", dtest::failures);
  return dtest::failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

int main(int argc, char** argv) {
  if (argc == 4 && strcmp(argv[1], "random") == 0) return run_random(strtoull(argv[2], nullptr, 10), argv[3]);
  if (argc == 3 && strcmp(argv[1], "read") == 0) {
    mmio::CSR<uint32_t, double>* a; EventArray<uint32_t, double>* ev;
    read(argv[2], &a, &ev);
    while (step_forward(a, ev)) {}
    while (step_back(a, ev)) {}
    printf("read OK: %u steps, %zu events, base nnz %u\n", ev->nsteps, ev->nevents, a->nnz);
    mmio::CSR_destroy(&a);
    EventArray_destroy(&ev);
    return 0;
  }
  fprintf(stderr, "usage: %s random <seed> <outdir> | read <file>\n", argv[0]);
  return EXIT_FAILURE;
}
