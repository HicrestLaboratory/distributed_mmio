#ifndef __DMMIO_DYNAMIC_EVENTS_H__
#define __DMMIO_DYNAMIC_EVENTS_H__

#include <cstddef>
#include <cstdint>

namespace mmio::dynamic {

  /// @brief Effect of a net event on the matrix structure.
  enum class Kind : int8_t {
    Insert, ///< a missing edge becomes present
    Delete, ///< a present edge becomes missing
    Update  ///< a present edge changes value (valued matrices only)
  };

  /// @brief Net changes of a dynamic matrix for the timestamps >= 1.
  ///
  /// Events of the same timestamp ("step") are stored together: step `s` has
  /// timestamp `times[s]` and its events are `step_ptr[s] .. step_ptr[s+1]-1`.
  /// Within a step, each edge appears at most once and events are sorted by
  /// (row, col). Timestamp 0 is never stored here: it forms the base matrix.
  ///
  /// `val[k]` is the signed change of the edge value (NULL for pattern
  /// matrices): Insert sets the value to `val`, Update adds `val`, and Delete
  /// stores minus the removed value, so that every step can be undone exactly.
  ///
  /// `position` is the number of steps applied so far (0 = state at timestamp
  /// 0, `nsteps` = end). Move it with the functions below.
  template<typename IT, typename VT>
  struct EventArray {
    IT nrows;
    IT ncols;
    uint32_t  nsteps;
    uint32_t *times;     // [nsteps]
    size_t   *step_ptr;  // [nsteps + 1]
    size_t    nevents;
    IT   *row;           // [nevents]
    IT   *col;           // [nevents]
    Kind *kind;          // [nevents]
    VT   *val;           // [nevents], NULL for pattern matrices
    uint32_t position;
  };

  /// @brief Read-only view of the events of one full step.
  template<typename IT, typename VT>
  struct StepView {
    uint32_t time;
    size_t count;
    const IT   *row;
    const IT   *col;
    const Kind *kind;
    const VT   *val;     // NULL for pattern matrices
  };

  template<typename IT, typename VT>
  bool has_next(const EventArray<IT, VT>* ev);

  template<typename IT, typename VT>
  bool has_prev(const EventArray<IT, VT>* ev);

  /// @brief Step that the next forward move applies. Aborts if there is none.
  template<typename IT, typename VT>
  StepView<IT, VT> next_step(const EventArray<IT, VT>* ev);

  /// @brief Step that the next backward move undoes. Aborts if there is none.
  template<typename IT, typename VT>
  StepView<IT, VT> prev_step(const EventArray<IT, VT>* ev);

  /// @brief Advances the position by one step. Aborts at the end.
  template<typename IT, typename VT>
  void move_forward(EventArray<IT, VT>* ev);

  /// @brief Moves the position back by one step. Aborts at the start.
  template<typename IT, typename VT>
  void move_back(EventArray<IT, VT>* ev);

  /// @brief Timestamp of the current state (0 at position 0).
  template<typename IT, typename VT>
  uint32_t current_time(const EventArray<IT, VT>* ev);

  template<typename IT, typename VT>
  void EventArray_destroy(EventArray<IT, VT>** ev);

} // namespace mmio::dynamic

#endif // __DMMIO_DYNAMIC_EVENTS_H__
