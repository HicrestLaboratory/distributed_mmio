#ifndef __DMMIO_DYNAMIC_UPDATE_H__
#define __DMMIO_DYNAMIC_UPDATE_H__

#include "../mmio/mmio.h"
#include "events.h"

namespace mmio::dynamic {

  enum class Direction {
    Forward, ///< apply the step
    Backward ///< undo the step (each event with the opposite sign)
  };

  /// @brief Applies or undoes one full step on a base matrix.
  ///
  /// The base must be in the state right before the step (Forward) or right
  /// after it (Backward). It is updated by merging, into newly allocated
  /// arrays that replace the old ones, so the standard `*_destroy` functions
  /// keep working. Entries stay sorted (by row then column for COO).
  ///
  /// Aborts if the step does not match the base (e.g. inserting an edge that
  /// is already present), which means the base and the position went out of sync.
  template<typename IT, typename VT>
  void update(mmio::COO<IT, VT>* base, StepView<IT, VT> step, Direction dir = Direction::Forward);

  template<typename IT, typename VT>
  void update(mmio::CSR<IT, VT>* base, StepView<IT, VT> step, Direction dir = Direction::Forward);

  template<typename IT, typename VT>
  void update(mmio::CSC<IT, VT>* base, StepView<IT, VT> step, Direction dir = Direction::Forward);

  template<typename IT, typename VT>
  void update(mmio::CSX<IT, VT>* base, StepView<IT, VT> step, Direction dir = Direction::Forward);

  /// @brief Applies the next step to `base` and advances `ev`.
  /// @return false (and does nothing) if there is no next step
  template<typename Base, typename IT, typename VT>
  bool step_forward(Base* base, EventArray<IT, VT>* ev) {
    if (!has_next(ev)) return false;
    update(base, next_step(ev), Direction::Forward);
    move_forward(ev);
    return true;
  }

  /// @brief Undoes the previous step on `base` and moves `ev` back.
  /// @return false (and does nothing) if there is no previous step
  template<typename Base, typename IT, typename VT>
  bool step_back(Base* base, EventArray<IT, VT>* ev) {
    if (!has_prev(ev)) return false;
    update(base, prev_step(ev), Direction::Backward);
    move_back(ev);
    return true;
  }

} // namespace mmio::dynamic

#endif // __DMMIO_DYNAMIC_UPDATE_H__
