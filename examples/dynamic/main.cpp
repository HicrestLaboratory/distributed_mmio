// Local read of a dynamic matrix: build the base as CSR, walk forward through
// every timestamp, then back to timestamp 0.
#include <cstdio>
#include <string>

#include <mmio/mmio.h>
#include <mmio/utils.h>
#include <dynamic/dynamic.h>

using namespace mmio::dynamic;

static const char* kind_name(Kind k) {
  return k == Kind::Insert ? "insert" : (k == Kind::Delete ? "delete" : "update");
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <file.mtxd|file.bmtxd>\n", argv[0]);
    return 1;
  }

  // Two independent parts: the base (timestamp 0) and the event array
  mmio::CSR<uint32_t, double>* A;
  EventArray<uint32_t, double>* ev;
  read(argv[1], &A, &ev);
  printf("%u steps, %zu net events\n", ev->nsteps, ev->nevents);
  mmio::utils::CSR_print_as_dense(A, "time 0");

  // Forward: look at the events of the next step, then apply it
  while (has_next(ev)) {
    StepView<uint32_t, double> s = next_step(ev);
    printf("\nstep to time %u:", s.time);
    for (size_t k = 0; k < s.count; k++)
      printf(" %s(%u,%u)%+g", kind_name(s.kind[k]), s.row[k] + 1, s.col[k] + 1, s.val[k]);
    printf("\n");
    step_forward(A, ev);
    mmio::utils::CSR_print_as_dense(A, "time " + std::to_string(current_time(ev)));
  }

  // Backward: undo every step
  while (step_back(A, ev)) {}
  mmio::utils::CSR_print_as_dense(A, "\nback to time " + std::to_string(current_time(ev)));

  mmio::CSR_destroy(&A);
  EventArray_destroy(&ev);
  return 0;
}
