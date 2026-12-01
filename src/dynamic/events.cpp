#include <cstdio>
#include <cstdlib>

#include "../../include/dynamic/events.h"

namespace mmio::dynamic {

  [[noreturn]] static void misuse(const char* msg) {
    fprintf(stderr, "dmmio dynamic: %s\n", msg);
    fflush(stderr);
    std::abort();
  }

  template<typename IT, typename VT>
  static StepView<IT, VT> view(const EventArray<IT, VT>* ev, uint32_t s) {
    size_t a = ev->step_ptr[s], b = ev->step_ptr[s + 1];
    return {ev->times[s], b - a, ev->row + a, ev->col + a, ev->kind + a, ev->val ? ev->val + a : nullptr};
  }

  template<typename IT, typename VT>
  bool has_next(const EventArray<IT, VT>* ev) { return ev->position < ev->nsteps; }

  template<typename IT, typename VT>
  bool has_prev(const EventArray<IT, VT>* ev) { return ev->position > 0; }

  template<typename IT, typename VT>
  StepView<IT, VT> next_step(const EventArray<IT, VT>* ev) {
    if (!has_next(ev)) misuse("next_step: already at the last step");
    return view(ev, ev->position);
  }

  template<typename IT, typename VT>
  StepView<IT, VT> prev_step(const EventArray<IT, VT>* ev) {
    if (!has_prev(ev)) misuse("prev_step: already at timestamp 0");
    return view(ev, ev->position - 1);
  }

  template<typename IT, typename VT>
  void move_forward(EventArray<IT, VT>* ev) {
    if (!has_next(ev)) misuse("move_forward: already at the last step");
    ev->position++;
  }

  template<typename IT, typename VT>
  void move_back(EventArray<IT, VT>* ev) {
    if (!has_prev(ev)) misuse("move_back: already at timestamp 0");
    ev->position--;
  }

  template<typename IT, typename VT>
  uint32_t current_time(const EventArray<IT, VT>* ev) {
    return ev->position == 0 ? 0 : ev->times[ev->position - 1];
  }

  template<typename IT, typename VT>
  void EventArray_destroy(EventArray<IT, VT>** ev) {
    if (ev == nullptr || *ev == nullptr) return;
    free((*ev)->times);
    free((*ev)->step_ptr);
    free((*ev)->row);
    free((*ev)->col);
    free((*ev)->kind);
    free((*ev)->val);
    free(*ev);
    *ev = nullptr;
  }

} // namespace mmio::dynamic

#define DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(IT, VT) \
  template bool mmio::dynamic::has_next(const EventArray<IT, VT>*); \
  template bool mmio::dynamic::has_prev(const EventArray<IT, VT>*); \
  template mmio::dynamic::StepView<IT, VT> mmio::dynamic::next_step(const EventArray<IT, VT>*); \
  template mmio::dynamic::StepView<IT, VT> mmio::dynamic::prev_step(const EventArray<IT, VT>*); \
  template void mmio::dynamic::move_forward(EventArray<IT, VT>*); \
  template void mmio::dynamic::move_back(EventArray<IT, VT>*); \
  template uint32_t mmio::dynamic::current_time(const EventArray<IT, VT>*); \
  template void mmio::dynamic::EventArray_destroy(EventArray<IT, VT>**);

using mmio::dynamic::EventArray;

DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(uint32_t, float)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(uint32_t, double)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(uint64_t, float)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(uint64_t, double)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(int, float)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(int, double)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(int64_t, float)
DYNAMIC_EVENTS_EXPLICIT_TEMPLATE_INST(int64_t, double)
