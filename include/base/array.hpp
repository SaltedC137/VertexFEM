#pragma once

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef VFEM_ARRAY_HPP
#define VFEM_ARRAY_HPP

#include "config.hpp" // IWYU pragma: keep
#include "error.hpp"
#include "mem_manager.hpp"

#include <cassert>
#include <cstring>
#include <span>

#ifdef VFEM_USE_OPENMP
#include <omp.h> // for parallelization
#endif

namespace vfem {

/**
 * @concept ArrayElement
 * @brief Constrains element types usable within Array, Matrix, and Tensor
 * containers.
 *
 * Requires `T` to satisfy `DeviceCopyable<T>`, mandating
 * `std::is_trivially_copyable_v<T>` and `std::is_standard_layout_v<T>`. This
 * ensures:
 * - Bitwise copyability (POD-like layout) required for Host <-> Device data
 * transfers (via cudaMemcpy, OpenMP target offload, or DMA) managed by
 * MemoryManager.
 * - Exclusion of types with virtual tables (vptr) or non-trivial destructors.
 * Pointer accessibility and host/device ABI compatibility remain caller
 * requirements.
 */
template <typename T>
concept ArrayElement = DeviceCopyable<T>;

template <ArrayElement T> class Array;
template <ArrayElement T> class Matrix;
template <ArrayElement T> class Tensor;

template <typename I>
using permute_index_t =
    std::remove_cvref_t<decltype(std::declval<const I &>()[0])>;

template <typename I>
concept PermutationIndices =
    requires(const I &idx) {
      { idx.size() } -> std::integral;
    } && std::signed_integral<permute_index_t<I>> &&
    (std::same_as<I, Array<permute_index_t<I>>> ||
     std::ranges::contiguous_range<const I>);

struct alignas(64) GuardCounter {
  std::atomic<int> value{0};
};

template <ArrayElement T, MemorySide S, AccessMode M> class AccessGuard;

/**
 * @class AccessGuard
 * @brief Scoped RAII access guard managing data synchronization, access
 * privilege, and structural locking.
 *
 * AccessGuard provides direct pointer access to the memory buffer of an Array
 * on a specified MemorySide with compile-time access mode enforcement.
 *
 * ### Dual-Memory Architecture & State Synchronization
 * When created via container accessors (e.g. hostRead(), deviceWrite()), the
 * underlying MemoryManager evaluates the container's MemoryState (EMPTY,
 * UNINITIALIZED, HOST_VALID, DEVICE_VALID, SYNCHRONIZED):
 * - @b READ_ONLY: If data on the requested side is stale, an automatic transfer
 * (D2H or H2D) is issued, transitioning the state to
 * `MemoryState::SYNCHRONIZED`.
 * - @b WRITE_ONLY: Bypasses data transfer, marks the target side as exclusively
 * valid
 *   (`HOST_VALID` or `DEVICE_VALID`), and invalidates the opposite side.
 * - @b READ_WRITE: Synchronizes stale data to the target side if necessary,
 * then marks the target side as exclusively valid, invalidating the opposite
 * side for subsequent writes.
 *
 * ### Access Privilege Enforcement
 * - If `M == AccessMode::READ_ONLY`, `pointer` resolves to `const T*` and
 * `reference` to `const T&`.
 * - If `M == AccessMode::WRITE_ONLY` or `AccessMode::READ_WRITE`, `pointer`
 * resolves to `T*` and `reference` to `T&`.
 *
 * ### Structural Modification Locking (Container Pinning)
 * Guards retain shared storage and a shared access counter: positive values
 * count readers, and -1 denotes an exclusive writer. While any guard is active,
 * structural mutations on
 * the Array (resize(), reserve(), setSize(), clear(), reallocation) are
 * prohibited and will raise an error via `ensureNoActiveGuards()`. Upon
 * destruction or release, the lease is released. Access acquisition and
 * structural operations require external host-thread serialization. Device
 * work must complete before its guard is released.
 *
 * AccessGuard is non-copyable (move-only) to guarantee unique RAII ownership of
 * each active lease.
 *
 * @tparam T Element type satisfying ArrayElement.
 * @tparam S Target memory side (MemorySide::HOST or MemorySide::DEVICE).
 * @tparam M Access mode (AccessMode::READ_ONLY, AccessMode::WRITE_ONLY, or
 * AccessMode::READ_WRITE).
 */
template <ArrayElement T, MemorySide S, AccessMode M> class AccessGuard {
  static constexpr bool IsReadOnly = (M == AccessMode::READ_ONLY);
  using PointerType = std::conditional_t<IsReadOnly, const T *, T *>;

public:
  using value_type      = T;
  using pointer         = PointerType;
  using reference       = std::conditional_t<IsReadOnly, const T &, T &>;
  using iterator        = pointer;
  using difference_type = std::ptrdiff_t;

  pointer data() const noexcept { return ptr_; }
  int size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }

  reference operator[](int index) const {
    VFEM_HOT_ASSERT(index >= 0 && index < size_,
                    "AccessGuard::operator[]: OOB");
    return ptr_[index];
  }

  iterator begin() const noexcept { return ptr_; }
  iterator end() const noexcept { return size_ > 0 ? ptr_ + size_ : ptr_; }

  operator pointer() const noexcept { return ptr_; }

  std::span<std::conditional_t<IsReadOnly, const T, T>> span() const noexcept {
    return {ptr_, static_cast<std::size_t>(size_)};
  }

  AccessGuard(const AccessGuard &)            = delete;
  AccessGuard &operator=(const AccessGuard &) = delete;

  AccessGuard(AccessGuard &&other) noexcept
      : ptr_(other.ptr_), size_(other.size_), owner_(std::move(other.owner_)),
        memory_(std::move(other.memory_)) {
    other.ptr_   = nullptr;
    other.size_  = 0;
    other.owner_ = nullptr;
  }

  AccessGuard &operator=(AccessGuard &&other) noexcept {
    if (this != &other) {
      release();
      ptr_         = other.ptr_;
      size_        = other.size_;
      owner_       = std::move(other.owner_);
      memory_      = std::move(other.memory_);
      other.ptr_   = nullptr;
      other.size_  = 0;
      other.owner_ = nullptr;
    }
    return *this;
  }

  ~AccessGuard() noexcept { release(); };

private:
  friend class Array<T>;

  AccessGuard(int n, Array<T> *owner) : size_(n) {
    if (owner == nullptr || n < 0) {
      size_ = 0;
      return;
    }
    auto counter = owner->ensureGuardCounter();
    int expected = counter->value.load(std::memory_order_relaxed);
    if constexpr (IsReadOnly) {
      while (expected >= 0 && expected < std::numeric_limits<int>::max() &&
             !counter->value.compare_exchange_weak(expected, expected + 1,
                                                   std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
      }
      if (expected < 0 || expected == std::numeric_limits<int>::max()) {
        ptr_  = nullptr;
        size_ = 0;
        vfemError("AccessGuard: conflicting access or too many readers");
        return;
      }
    } else {
      expected = 0;
      if (!counter->value.compare_exchange_strong(expected, -1,
                                                  std::memory_order_acquire,
                                                  std::memory_order_relaxed)) {
        ptr_  = nullptr;
        size_ = 0;
        vfemError("AccessGuard: conflicting access");
        return;
      }
    }
    owner_ = std::move(counter);

#ifdef __cpp_exceptions
    try {
#endif
      if constexpr (IsReadOnly) {
        ptr_ = owner->acquireRead(S, n, false);
      } else if constexpr (M == AccessMode::WRITE_ONLY) {
        ptr_ = owner->acquireWrite(S, n, false);
      } else {
        ptr_ = owner->acquireRW(S, n, false);
      }
#ifdef __cpp_exceptions
    } catch (...) {
      release();
      throw;
    }
#endif
    if (n > 0 && ptr_ == nullptr) {
      release();
      return;
    }
    memory_ = owner->memory_;
  }

  void release() noexcept {
    if (owner_) {
      if constexpr (IsReadOnly) {
        owner_->value.fetch_sub(1, std::memory_order_release);
      } else {
        owner_->value.fetch_add(1, std::memory_order_release);
      }
      owner_.reset();
    }
    memory_.reset();
    ptr_  = nullptr;
    size_ = 0;
  }

  pointer ptr_{nullptr};
  int size_{0};
  std::shared_ptr<GuardCounter> owner_;
  Memory<T> memory_;
};

/**
 * @brief Host read-only access guard.
 *
 * Provides `const T*` pointer access to host memory. Triggers a Device-to-Host
 * (D2H) transfer if current state is `DEVICE_VALID`, updating state to
 * `MemoryState::SYNCHRONIZED`. Pins container structure against reallocation
 * while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using HostReadGuard = AccessGuard<T, MemorySide::HOST, AccessMode::READ_ONLY>;

/**
 * @brief Host write-only access guard.
 *
 * Provides mutable `T*` pointer access to host memory. Bypasses D2H transfer,
 * marks host data as exclusively valid (`MemoryState::HOST_VALID`), and
 * invalidates any device copy. Pins container structure against reallocation
 * while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using HostWriteGuard = AccessGuard<T, MemorySide::HOST, AccessMode::WRITE_ONLY>;

/**
 * @brief Host read-write access guard.
 *
 * Provides mutable `T*` pointer access to host memory. Triggers D2H transfer if
 * current state is `DEVICE_VALID`, then marks host data as exclusively valid
 * (`MemoryState::HOST_VALID`), invalidating the device copy. Pins container
 * structure against reallocation while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using HostRWGuard = AccessGuard<T, MemorySide::HOST, AccessMode::READ_WRITE>;

/**
 * @brief Device (GPU) read-only access guard.
 *
 * Provides `const T*` pointer access to device memory for GPU kernels or
 * accelerator routines. Triggers a Host-to-Device (H2D) transfer if current
 * state is `HOST_VALID`, updating state to `MemoryState::SYNCHRONIZED`. Pins
 * container structure against reallocation while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using DeviceReadGuard =
    AccessGuard<T, MemorySide::DEVICE, AccessMode::READ_ONLY>;

/**
 * @brief Device (GPU) write-only access guard.
 *
 * Provides mutable `T*` pointer access to device memory for GPU kernels.
 * Bypasses H2D transfer, marks device data as exclusively valid
 * (`MemoryState::DEVICE_VALID`), and invalidates the host copy. Pins container
 * structure against reallocation while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using DeviceWriteGuard =
    AccessGuard<T, MemorySide::DEVICE, AccessMode::WRITE_ONLY>;

/**
 * @brief Device (GPU) read-write access guard.
 *
 * Provides mutable `T*` pointer access to device memory. Triggers H2D transfer
 * if current state is `HOST_VALID`, then marks device data as exclusively valid
 * (`MemoryState::DEVICE_VALID`), invalidating the host copy. Pins container
 * structure against reallocation while active.
 *
 * @tparam T Element type satisfying ArrayElement.
 */
template <ArrayElement T>
using DeviceRWGuard =
    AccessGuard<T, MemorySide::DEVICE, AccessMode::READ_WRITE>;

/**
 * @class Array
 * @brief 1D dense array supporting heterogeneous memory, zero-copy wrapping,
 * lazy synchronization, and RAII guard tracking.
 *
 * @details Array manages a contiguous 1D buffer backed by @c Memory<T>,
 * abstracting dual-space memory management between Host (CPU) and Device
 * (GPU/accelerator). Key features include:
 * - Lazy data synchronization: Migrates data on demand between Host and Device
 * upon request, tracking state transitions (UNINITIALIZED, HOST_VALID,
 * DEVICE_VALID, SYNCHRONIZED).
 * - Zero-copy wrapping & aliasing: Wraps external pointers or creates sub-views
 * without copying.
 * - RAII access guard tracking: Tracks active @c AccessGuard references via
 * atomic @c active_guards_ to prevent structural reallocations while raw
 * pointers are in use.
 * - Standard container compatibility: Exposes standard STL type aliases and
 * contiguous iterators.
 *
 * @tparam T Element type, constrained by the @c ArrayElement concept (requires
 * @c DeviceCopyable<T>).
 */

template <typename T> class BlockArray;
template <ArrayElement T> void swap(Array<T> &a, Array<T> &b) noexcept;
template <ArrayElement T> void swap(Matrix<T> &a, Matrix<T> &b) noexcept;
template <ArrayElement T> void swap(Tensor<T> &a, Tensor<T> &b) noexcept;
template <typename T> void swap(BlockArray<T> &a, BlockArray<T> &b) noexcept;

template <ArrayElement T> class Array {

protected:
  Memory<T> memory_;
  int size_{0};
  mutable std::atomic<std::uint8_t> guard_init_state_{0};
  mutable std::shared_ptr<GuardCounter> active_guards_;

public:
  using value_type      = T;
  using size_type       = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference       = T &;
  using const_reference = const T &;
  using pointer         = T *;
  using const_pointer   = const T *;
  // STL-Compatible Iterators
  using iterator               = T *;
  using const_iterator         = const T *;
  using reverse_iterator       = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

private:
  template <ArrayElement> friend class Array;
  template <ArrayElement> friend class Matrix;
  template <ArrayElement, MemorySide, AccessMode> friend class AccessGuard;

  std::shared_ptr<GuardCounter> ensureGuardCounter() const {
    for (;;) {
      const std::uint8_t st = guard_init_state_.load(std::memory_order_acquire);
      if (st == 2U) [[likely]] {
        return active_guards_;
      }
      if (st == 0U) {
        std::uint8_t expected = 0U;
        if (guard_init_state_.compare_exchange_strong(
                expected, 1U, std::memory_order_acq_rel,
                std::memory_order_acquire)) {
#ifdef __cpp_exceptions
          try {
            active_guards_ = std::shared_ptr<GuardCounter>(new GuardCounter{});
          } catch (...) {
            guard_init_state_.store(0U, std::memory_order_release);
            throw;
          }
#else
          active_guards_ = std::shared_ptr<GuardCounter>(new GuardCounter{});
#endif
          guard_init_state_.store(2U, std::memory_order_release);
          return active_guards_;
        }
      }
      std::this_thread::yield();
    }
  }

  void resetGuardCounter() noexcept {
    active_guards_.reset();
    guard_init_state_.store(0U, std::memory_order_relaxed);
  }

  int activeGuardCount() const noexcept {
    if (guard_init_state_.load(std::memory_order_acquire) != 2U) [[likely]] {
      return 0;
    }
    return active_guards_->value.load(std::memory_order_acquire);
  }

  bool ensureNoActiveGuards(const char *op) const {
    if (activeGuardCount() != 0) [[unlikely]] {
      vfemError(std::string("Array::") + op +
                ": cannot modify structure while AccessGuard is alive");
      return false;
    }
    return true;
  }

  static constexpr MemoryClass toMc(MemorySide s) noexcept {
    return s == MemorySide::HOST ? MemoryClass::HOST : MemoryClass::DEVICE;
  }

  bool isUnintialized() const noexcept {
    return capacity() > 0 && !memory_.hostIsValid() && !memory_.deviceIsValid();
  }

  static Memory<T> allocateLike(const Memory<T> &proto, int cap) {
    if constexpr (requires {
                    proto.getHostMemType();
                    proto.getDeviceMemType();
                  }) {
      Memory<T> m(cap, proto.getHostMemType(), proto.getDeviceMemType());
      m.useDevice(proto.useDevice());
      return m;
    } else if constexpr (requires {
                           proto.hostMemType();
                           proto.deviceMemType();
                         }) {
      Memory<T> m(cap, proto.hostMemType(), proto.deviceMemType());
      m.useDevice(proto.useDevice());
      return m;
    } else {
      Memory<T> m(cap);
      m.useDevice(proto.useDevice());
      return m;
    }
  }

  const T *acquireRead(MemorySide side, int count,
                       bool check_guards = true) const {
    if (check_guards && activeGuardCount() < 0) [[unlikely]] {
      vfemError("Array::acquireRead: active writer");
      return nullptr;
    }
    if (count < 0 || count > size_) [[unlikely]] {
      vfemError("Array::acquireRead: invalid count");
      return nullptr;
    }
    if (count == 0) {
      return nullptr;
    }
    return memory_.read(toMc(side), count);
  }

  T *acquireWrite(MemorySide side, int count, bool check_guards = true) {
    if (check_guards && !ensureNoActiveGuards("acquireWrite")) {
      return nullptr;
    }
    if (count < 0 || count > size_) [[unlikely]] {
      vfemError("Array::acquireWrite: invalid count");
      return nullptr;
    }
    if (count == 0) {
      return nullptr;
    }
    if (isUnintialized()) {
      return memory_.write(toMc(side), capacity());
    }
    return memory_.write(toMc(side), count);
  }

  T *acquireRW(MemorySide side, int count, bool check_guards = true) {
    if (check_guards && !ensureNoActiveGuards("acquireRW")) {
      return nullptr;
    }
    if (count < 0 || count > size_) [[unlikely]] {
      vfemError("Array::acquireRW: invalid count");
      return nullptr;
    }
    if (count == 0) {
      return nullptr;
    }
    if (isUnintialized()) {
      return memory_.write(toMc(side), capacity());
    }
    return memory_.readWrite(toMc(side), count);
  }

  void growTo(int min_capacity) {
    const int cur_cap = capacity();
    const int new_cap = (cur_cap > std::numeric_limits<int>::max() / 2)
                            ? min_capacity
                            : std::max(min_capacity, 2 * cur_cap);

    Memory<T> new_mem = allocateLike(memory_, new_cap);
    if (new_mem.capaCity() != new_cap) {
      return;
    }
    if (size_ > 0 && !isUnintialized()) {
      if (memory_.deviceIsValid() && !memory_.hostIsValid() &&
          memory_.useDevice()) {
        const T *d_old = acquireRead(MemorySide::DEVICE, size_, false);
        T *d_dst       = new_mem.write(MemoryClass::DEVICE, new_cap);
        if (d_old == nullptr || d_dst == nullptr ||
            !MemoryManager::get().copy(d_dst, new_mem.getDeviceMemType(), d_old,
                                       memory_.getDeviceMemType(),
                                       byteSize())) {
          vfemError("Array::growTo: device-to-device migration failed");
          return;
        }
      } else {
        const T *old = acquireRead(MemorySide::HOST, size_, false);
        T *dst       = new_mem.write(MemoryClass::HOST, new_cap);
        if (old == nullptr || dst == nullptr) {
          return;
        }
        std::memcpy(dst, old, byteSize());
      }
    }
    memory_ = std::move(new_mem);
    resetGuardCounter();
  }

  void shrinkToSize() {
    if (size_ == 0) {
      memory_.reset();
      resetGuardCounter();
      return;
    }
    if (size_ == capacity()) {
      return;
    }
    Memory<T> new_mem = allocateLike(memory_, size_);
    if (new_mem.capaCity() != size_) {
      return;
    }
    if (!isUnintialized()) {
      if (memory_.deviceIsValid() && !memory_.hostIsValid() &&
          memory_.useDevice()) {
        const T *d_old = acquireRead(MemorySide::DEVICE, size_, false);
        T *d_dst       = new_mem.write(MemoryClass::DEVICE, size_);
        if (d_old == nullptr || d_dst == nullptr ||
            !MemoryManager::get().copy(d_dst, new_mem.getDeviceMemType(), d_old,
                                       memory_.getDeviceMemType(),
                                       byteSize())) {
          vfemError("Array::shrinkToSize: device-to-device migration failed");
          return;
        }
      } else {
        const T *old = acquireRead(MemorySide::HOST, size_, false);
        T *dst       = new_mem.write(MemoryClass::HOST, size_);
        if (old == nullptr || dst == nullptr) {
          return;
        }
        std::memcpy(dst, old, byteSize());
      }
    }
    memory_ = std::move(new_mem);
    resetGuardCounter();
  }

public:
  Array() noexcept = default;

  explicit Array(MemType mt) : memory_(mt) {}
  explicit Array(int n) : memory_(n), size_(memory_.capaCity()) {}
  Array(int n, MemType mt) : memory_(n, mt), size_(memory_.capaCity()) {}
  Array(int n, MemType h_mt, MemType d_mt)
      : memory_(n, h_mt, d_mt), size_(memory_.capaCity()) {}

  Array(T *p, int n, bool own) : Array(p, n, MemType::HOST, own) {}

  Array(T *p, int n, MemType mt, bool own) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::Array(ptr): negative size");
      return;
    }
    if (n == 0 && p != nullptr && own) {
      memory_.wrap(p, 1, mt, own);
      size_ = 0;
    } else {
      memory_.wrap(p, n, mt, own);
      size_ = memory_.capaCity();
    }
  }

  Array(std::initializer_list<T> init) {
    if (init.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      vfemError("Array: initializer list exceeds maximum size");
      return;
    }
    memory_.allocate(static_cast<int>(init.size()));
    size_ = memory_.capaCity();
    if (size_ > 0) {
      T *dst_ = acquireWrite(MemorySide::HOST, size_);
      if (dst_ != nullptr) {
        std::ranges::copy(init, dst_);
      }
    }
  }

  template <std::ranges::sized_range R>
    requires(!std::same_as<std::remove_cvref_t<R>, Array<T>> &&
             std::convertible_to<std::ranges::range_value_t<R>, T>)
  explicit Array(R &&range) {
    const auto count = std::ranges::size(range);
    if (std::cmp_greater(count, std::numeric_limits<int>::max())) {
      vfemError("Array: range exceeds maximum size");
      return;
    }
    memory_.allocate(static_cast<int>(count));
    size_ = memory_.capaCity();
    if (size_ > 0) {
      T *dst = acquireWrite(MemorySide::HOST, size_);
      if (dst != nullptr) {
        std::ranges::copy(range, dst);
      }
    }
  }

  Array(const Array &other)
      : memory_(allocateLike(other.memory_, other.size_)),
        size_(memory_.capaCity()) {
    if (size_ > 0 && !other.isUnintialized()) {
      if (other.memory_.deviceIsValid() && !other.memory_.hostIsValid() &&
          other.memory_.useDevice()) {
        const T *d_src = other.acquireRead(MemorySide::DEVICE, size_);
        T *d_dst       = memory_.write(MemoryClass::DEVICE, size_);
        if (d_src == nullptr || d_dst == nullptr ||
            !MemoryManager::get().copy(d_dst, memory_.getDeviceMemType(), d_src,
                                       other.memory_.getDeviceMemType(),
                                       byteSize())) {
          vfemError("Array::Array(const Array&): device copy failed");
          memory_.reset();
          size_ = 0;
        }
      } else {
        const T *src = other.acquireRead(MemorySide::HOST, size_);
        T *dst = (src != nullptr) ? acquireWrite(MemorySide::HOST, size_, false)
                                  : nullptr;
        if (src == nullptr || dst == nullptr) {
          memory_.reset();
          size_ = 0;
          return;
        }
        std::memcpy(dst, src, byteSize());
      }
    }
  }

  template <ArrayElement CT>
    requires(!std::same_as<CT, T> && std::convertible_to<CT, T>)
  explicit Array(const Array<CT> &other)
      : memory_(other.size_, other.memory_.getHostMemType(),
                other.memory_.getDeviceMemType()),
        size_(memory_.capaCity()) {
    memory_.useDevice(other.memory_.useDevice());
    if (size_ > 0) {
      auto src = other.hostRead();
      if (src.size() != size_) {
        memory_.reset();
        size_ = 0;
        return;
      }
      T *dst = acquireWrite(MemorySide::HOST, size_);
      if (dst == nullptr) {
        memory_.reset();
        size_ = 0;
        return;
      }
      for (int i = 0; i < size_; ++i) {
        dst[i] = static_cast<T>(src[i]);
      }
    }
  }

  Array(Array &&other) noexcept
      : memory_(std::move(other.memory_)), size_(other.size_),
        guard_init_state_(
            other.guard_init_state_.load(std::memory_order_acquire)),
        active_guards_(std::move(other.active_guards_)) {
    other.size_ = 0;
    other.guard_init_state_.store(0U, std::memory_order_relaxed);
  }

  ~Array() = default;

  Array &operator=(const Array &other) {
    if (this != &other) {
      if (!ensureNoActiveGuards("operator=(const Array&)")) {
        return *this;
      }
      Array tmp(other);
      if (tmp.size_ != other.size_) {
        return *this;
      }
      memory_.swap(tmp.memory_);
      std::swap(size_, tmp.size_);
      resetGuardCounter();
    }
    return *this;
  }

  // NOLINTNEXTLINE(performance-noexcept-move-constructor,bugprone-exception-escape)
  Array &operator=(Array &&other) {
    if (this != &other) {
      if (!ensureNoActiveGuards("operator=(Array&&)") ||
          !other.ensureNoActiveGuards("operator=(Array&&) source")) {
        return *this;
      }

      memory_        = std::move(other.memory_);
      size_          = other.size_;
      active_guards_ = std::move(other.active_guards_);
      guard_init_state_.store(
          other.guard_init_state_.load(std::memory_order_acquire),
          std::memory_order_release);
      other.size_ = 0;
      other.guard_init_state_.store(0U, std::memory_order_relaxed);
    }
    return *this;
  }

  template <ArrayElement CT>
    requires(!std::same_as<CT, T> && std::convertible_to<CT, T>)
  Array &operator=(const Array<CT> &other) {
    if (!ensureNoActiveGuards("operator=(const Array<CT>&)")) {
      return *this;
    }
    auto src = other.hostRead();
    if (src.size() != other.size()) {
      return *this;
    }
    setSize(other.size());
    if (size_ != other.size()) {
      return *this;
    }
    if (size_ > 0) {
      T *dst = acquireWrite(MemorySide::HOST, size_);
      if (dst == nullptr) {
        return *this;
      }
      for (int i = 0; i < size_; ++i) {
        dst[i] = static_cast<T>(src[i]);
      }
    }
    return *this;
  }

  [[nodiscard]] static Array<T> aliasOf(const Array &base) {
    return aliasOf(base, 0, base.size_);
  }

  [[nodiscard]] static Array<T> aliasOf(const Array &base, int offset, int n) {
    if (offset < 0 || n < 0 || offset > base.size_ || n > base.size_ - offset)
        [[unlikely]] {
      vfemError("Array::alias_of: range out of bounds");
      return {};
    }
    if (base.activeGuardCount() < 0) [[unlikely]] {
      vfemError("Array::alias_of: active writer on base");
      return {};
    }
    Array out;
    if (n == 0) {
      out.memory_ = allocateLike(base.memory_, 0);
      return out;
    }
    out.memory_.makeAlias(base.memory_, offset, n);
    out.active_guards_ = base.ensureGuardCounter();
    out.guard_init_state_.store(2U, std::memory_order_release);
    out.size_ = n;
    return out;
  }

  [[nodiscard]] static Array<T> wrap(T *p, int n, MemType mt, bool own) {
    return Array(p, n, mt, own);
  }

  /**
   * @brief Rebinds this Array to reference a sub-range of another Array without
   * copying.
   *
   * Establishes a zero-copy alias of @p base starting at element index @p
   * offset with length @p n. Both arrays share the underlying MemoryRecord and
   * its host/device synchronization state.
   *
   * @param base Source Array whose memory is to be aliased.
   * @param offset Zero-based element offset into @p base.
   * @param n Number of elements in the sub-range view.
   *
   * @note Modifying elements through this Array will affect @p base and vice
   * versa.
   * @warning Active AccessGuards must not be alive on this instance when
   * rebinding.
   */
  void makeRef(const Array &base, int offset, int n) {
    if (!ensureNoActiveGuards("makeRef")) {
      return;
    }
    if (offset < 0 || n < 0 || offset > base.size_ || n > base.size_ - offset)
        [[unlikely]] {
      vfemError("Array::make_ref: range out of bounds");
      return;
    }
    Array replacement = aliasOf(base, offset, n);
    if (replacement.size_ != n) {
      return;
    }
    memory_        = std::move(replacement.memory_);
    active_guards_ = std::move(replacement.active_guards_);
    guard_init_state_.store(
        replacement.guard_init_state_.load(std::memory_order_acquire),
        std::memory_order_release);
    size_ = n;
  }

  /**
   * @brief Rebinds this Array to reference the entire storage of another Array.
   * Equivalent to `makeRef(base, 0, base.size())`.
   * @param base Source Array whose memory buffer is to be aliased.
   */
  void makeRef(const Array &base) { makeRef(base, 0, base.size_); }

  /**
   * @brief Rebinds this Array to wrap an externally allocated raw memory
   * buffer.
   *
   * Encapsulates external storage (e.g. MPI receive buffers, HYPRE vector
   * pointers, or stack memory) into VertexFEM's dual-memory management system.
   *
   * @param p Pointer to the external memory buffer.
   * @param n Number of elements in the buffer.
   * @param mt Memory space where @p p resides (HOST, DEVICE, MANAGED, etc.).
   * @param own If true, Array takes ownership and frees @p p on destruction;
   *            if false (default), the buffer is treated as a borrowed view.
   * @note Owned HOST pointers must come from new T[]; other types require a
   * matching registered deallocator. For pointers into this Array, use the
   * Array overload or a pointer within its current view on a valid memory side.
   */
  void makeRef(T *p, int n, MemType mt = MemType::HOST, bool own = false) {
    if (!ensureNoActiveGuards("makeRef(ptr)")) {
      return;
    }
    if (n < 0) [[unlikely]] {
      vfemError("Array::make_ref: negative size");
      return;
    }
    const T *current  = nullptr;
    bool owns_current = false;
    if (mt == memory_.getHostMemType()) {
      current      = memory_.rawHostPtr();
      owns_current = memory_.ownsHostPtr();
    } else if (mt == memory_.getDeviceMemType() && memory_.deviceIsValid()) {
      current      = memory_.read(MemoryClass::DEVICE, capacity());
      owns_current = memory_.ownsDevicePtr();
    }
    if (p != nullptr && current != nullptr) {
      const auto address = reinterpret_cast<std::uintptr_t>(p);
      const auto start   = reinterpret_cast<std::uintptr_t>(current);
      if (address >= start && address - start <= byteCapacity()) {
        const auto offset_bytes = address - start;
        if (offset_bytes % sizeof(T) != 0 ||
            static_cast<std::size_t>(n) > static_cast<std::size_t>(capacity()) -
                                              offset_bytes / sizeof(T)) {
          vfemError("Array::make_ref: range exceeds current storage");
          return;
        }
        if (!own || owns_current) {
          if (n == 0) {
            memory_.reset();
            resetGuardCounter();
          } else {
            memory_.makeAlias(memory_,
                              static_cast<int>(offset_bytes / sizeof(T)), n);
          }
          size_ = n;
          return;
        }
        if (offset_bytes != 0) {
          vfemError(
              "Array::make_ref: cannot adopt an interior borrowed pointer");
          return;
        }
      }
    }
    Array replacement(p, n, mt, own);
    if (replacement.size_ != n) {
      return;
    }
    memory_ = std::move(replacement.memory_);
    resetGuardCounter();
    size_ = n;
  }

  int size() const noexcept { return size_; }

  int capacity() const noexcept { return memory_.capaCity(); }

  bool empty() const noexcept { return size_ == 0; }

  std::size_t byteSize() const noexcept {
    return static_cast<std::size_t>(size_) * sizeof(T);
  }

  std::size_t byteCapacity() const noexcept {
    return static_cast<std::size_t>(capacity()) * sizeof(T);
  }

  std::size_t memoryUsage() const noexcept { return byteCapacity(); }

  void swap(Array &other) noexcept {
    if (this == &other) {
      return;
    }
    memory_.swap(other.memory_);
    std::swap(size_, other.size_);
    active_guards_.swap(other.active_guards_);
    const std::uint8_t s1 = guard_init_state_.load(std::memory_order_acquire);
    const std::uint8_t s2 =
        other.guard_init_state_.load(std::memory_order_acquire);
    guard_init_state_.store(s2, std::memory_order_release);
    other.guard_init_state_.store(s1, std::memory_order_release);
  }

  /**
   * @brief Pre-allocates storage capacity to accommodate at least @p n
   * elements.
   *
   * If @p n exceeds capacity(), triggers geometric growth and preserves
   * existing elements.
   * @param n Minimum desired capacity in elements.
   */
  void reserve(int n) {
    if (n < 0) {
      vfemError("Array::reserve: negative size");
      return;
    }
    if (!ensureNoActiveGuards("reserve")) {
      return;
    }
    if (n > capacity()) [[unlikely]] {
      growTo(n);
    }
  }

  /**
   * @brief Shrinks allocated buffer capacity to match the current size().
   * Releases excess memory back to the backend memory manager.
   */
  void shrinkToFit() {
    if (!ensureNoActiveGuards("shrinkToFit")) {
      return;
    }
    shrinkToSize();
  }

  /**
   * @brief Resizes the array to contain @p n elements.
   *
   * If @p n > capacity(), triggers capacity expansion and preserves existing
   * data. Extended elements are left uninitialized.
   * @param n Desired new size in elements.
   */
  void resize(int n) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::resize: negative");
      return;
    }
    if (!ensureNoActiveGuards("resize")) {
      return;
    }
    if (n > capacity()) {
      growTo(n);
      if (n > capacity()) {
        return;
      }
    }
    size_ = n;
  }

  /**
   * @brief Resizes the array to contain @p n elements, initializing new
   * elements with @p v.
   * @param n Desired new size in elements.
   * @param v Value to assign to all newly appended elements.
   */
  void resize(int n, const T &v) {
    const int old = size_;
    const T value = v;
    resize(n);
    if (size_ != n) {
      return;
    }
    if (n > old) {
      T *p = (old == 0) ? acquireWrite(MemorySide::HOST, size_)
                        : acquireRW(MemorySide::HOST, size_);
      if (p != nullptr) {
        std::fill(p + old, p + n, value);
      }
    }
  }

  /**
   * @brief Reallocates storage of exact size @p n with a specified memory type.
   * Discards previous contents and allocates a fresh buffer.
   * @param n Number of elements for the new allocation.
   * @param mt Backend memory type to allocate.
   */
  void resize(int n, MemType mt) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::resize: negative");
      return;
    }
    if (!ensureNoActiveGuards("resize(n, mt)")) {
      return;
    }
    const bool use_dev = memory_.useDevice();
    Memory<T> new_mem =
        (mt == MemType::PRESERVE) ? allocateLike(memory_, n) : Memory<T>(n, mt);
    if (new_mem.capaCity() != n) {
      return;
    }
    new_mem.useDevice(use_dev);
    memory_ = std::move(new_mem);
    resetGuardCounter();
    size_ = n;
  }

  /**
   * @brief Adjusts array size, reallocating storage without preserving existing
   * data if capacity is exceeded.
   *
   * Fast size adjustment. If @p n > capacity(), setSize() allocates a fresh
   * buffer of exact size @p n without copying old elements, avoiding memory
   * copy overhead during assembly loops.
   * @param n Desired element count.
   */
  void setSize(int n) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::set_size: negative");
      return;
    }
    if (!ensureNoActiveGuards("setSize")) {
      return;
    }
    if (n > capacity()) {
      Memory<T> new_mem = allocateLike(memory_, n);
      if (new_mem.capaCity() != n) {
        return;
      }
      memory_ = std::move(new_mem);
      resetGuardCounter();
    }
    size_ = n;
  }

  void setSize(int n, MemType mt) { resize(n, mt); }

  void clear() {
    if (!ensureNoActiveGuards("clear")) {
      return;
    }
    size_ = 0;
  }

  [[nodiscard]] HostReadGuard<T> hostRead() const {
    return {size_, const_cast<Array *>(this)};
  }

  [[nodiscard]] HostWriteGuard<T> hostWrite() { return {size_, this}; }

  [[nodiscard]] HostRWGuard<T> hostRW() { return {size_, this}; }

  [[nodiscard]] DeviceReadGuard<T> deviceRead() const {
    return {size_, const_cast<Array *>(this)};
  }

  [[nodiscard]] DeviceWriteGuard<T> deviceWrite() { return {size_, this}; }

  [[nodiscard]] DeviceRWGuard<T> deviceRW() { return {size_, this}; }

  [[nodiscard]] std::span<const T> view() const {
    if (size_ == 0) {
      return {};
    }
    const T *buffer = acquireRead(MemorySide::HOST, size_);
    return buffer != nullptr
               ? std::span<const T>{buffer, static_cast<std::size_t>(size_)}
               : std::span<const T>{};
  }

  [[nodiscard]] std::span<T> mutableView() {
    if (size_ == 0) {
      return {};
    }
    T *buffer = acquireRW(MemorySide::HOST, size_);
    return buffer != nullptr
               ? std::span<T>{buffer, static_cast<std::size_t>(size_)}
               : std::span<T>{};
  }

  // Architectural Rationale for Raw Pointers:
  // High-performance computing kernels and third-party scientific libraries
  // require raw pointers:
  //  1. MPI Communication: MPI_Send, MPI_Irecv require raw contiguous
  //  host/device buffers.
  //  2. OpenMP SIMD Loops: #pragma omp simd requires bare pointers for
  //  vectorization (AVX-512).
  //  3. HYPRE / PETSc Solvers: Direct integration with solver array interfaces.
  //  4. CUDA / HIP Launches: Direct kernel launches <<<grid, block>>> require
  //  raw device pointers.
  //
  // WARNING: Raw pointer accessors DO NOT register with active_guards_. The
  // caller must ensure the Array is not resized or destroyed while raw pointers
  // are held.

  const T *readPtr(bool on_dev = false) const {
    return acquireRead(on_dev ? MemorySide::DEVICE : MemorySide::HOST, size_);
  }

  T *writePtr(bool on_dev = false) {
    return acquireWrite(on_dev ? MemorySide::DEVICE : MemorySide::HOST, size_);
  }

  T *rwPtr(bool on_dev = false) {
    return acquireRW(on_dev ? MemorySide::DEVICE : MemorySide::HOST, size_);
  }

  const T *hostReadPtr() const { return acquireRead(MemorySide::HOST, size_); }
  T *hostWritePtr() { return acquireWrite(MemorySide::HOST, size_); }
  T *hostRWPtr() { return acquireRW(MemorySide::HOST, size_); }
  const T *deviceReadPtr() const {
    return acquireRead(MemorySide::DEVICE, size_);
  }
  T *deviceWritePtr() { return acquireWrite(MemorySide::DEVICE, size_); }
  T *deviceRWPtr() { return acquireRW(MemorySide::DEVICE, size_); }

  T &operator[](int i) {
    VFEM_HOT_ASSERT(i >= 0 && i < size_, "Array::operator[]: OOB");
    T *buffer = acquireRW(MemorySide::HOST, size_);
    if (buffer == nullptr) [[unlikely]] {
      std::abort();
    }
    return buffer[i];
  }

  const T &operator[](int i) const {
    VFEM_HOT_ASSERT(i >= 0 && i < size_, "Array::operator[]: OOB");
    const T *buffer = acquireRead(MemorySide::HOST, size_);
    if (buffer == nullptr) [[unlikely]] {
      std::abort();
    }
    return buffer[i];
  }

  T &at(int i) {
    if (i < 0 || i >= size_) [[unlikely]] {
      vfemError("Array::at: OOB");
      std::abort();
    }
    T *buffer = acquireRW(MemorySide::HOST, size_);
    if (buffer == nullptr) [[unlikely]] {
      std::abort();
    }
    return buffer[i];
  }

  const T &at(int i) const {
    if (i < 0 || i >= size_) [[unlikely]] {
      vfemError("Array::at: OOB");
      std::abort();
    }
    const T *buffer = acquireRead(MemorySide::HOST, size_);
    if (buffer == nullptr) [[unlikely]] {
      std::abort();
    }
    return buffer[i];
  }

  T &front() { return (*this)[0]; }
  const T &front() const { return (*this)[0]; }
  T &back() { return (*this)[size_ - 1]; }
  const T &back() const { return (*this)[size_ - 1]; }
  T &last() { return back(); }
  const T &last() const { return back(); }

  iterator begin() {
    return size_ > 0 ? acquireRW(MemorySide::HOST, size_) : nullptr;
  }
  iterator end() {
    T *buffer = size_ > 0 ? acquireRW(MemorySide::HOST, size_) : nullptr;
    return buffer != nullptr ? buffer + size_ : nullptr;
  }
  const_iterator begin() const {
    return size_ > 0 ? acquireRead(MemorySide::HOST, size_) : nullptr;
  }
  const_iterator end() const {
    const T *buffer =
        size_ > 0 ? acquireRead(MemorySide::HOST, size_) : nullptr;
    return buffer != nullptr ? buffer + size_ : nullptr;
  }
  const_iterator cbegin() const { return begin(); }
  const_iterator cend() const { return end(); }

  reverse_iterator rbegin() { return reverse_iterator(end()); }
  reverse_iterator rend() { return reverse_iterator(begin()); }
  const_reverse_iterator rbegin() const {
    return const_reverse_iterator(end());
  }
  const_reverse_iterator rend() const {
    return const_reverse_iterator(begin());
  }

  T *getData() { return begin(); }
  const T *getData() const { return begin(); }

  // copy all memory blocks
  void fill(const T &v) {
    if (size_ == 0) {
      return;
    }
    T *buffer = acquireWrite(MemorySide::HOST, size_);
    if (buffer == nullptr) [[unlikely]] {
      return;
    }
    std::fill(buffer, buffer + size_, v);
  }

  Array &operator=(const T &v) {
    fill(v);
    return *this;
  }

  void assign(const T *src, int n) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::assign: negative size");
      return;
    }
    if (!ensureNoActiveGuards("assign")) {
      return;
    }
    if (n == 0) {
      setSize(0);
      return;
    }
    if (src == nullptr) {
      vfemError("Array::assign: null source pointer with positive size");
      return;
    }
    const T *current       = memory_.rawHostPtr();
    const auto src_addr    = reinterpret_cast<std::uintptr_t>(src);
    const auto cur_addr    = reinterpret_cast<std::uintptr_t>(current);
    const bool is_internal = (current != nullptr && src_addr >= cur_addr &&
                              src_addr < cur_addr + byteCapacity());

    if (is_internal && n > capacity()) {
      const std::size_t max_avail =
          (cur_addr + byteCapacity() - src_addr) / sizeof(T);
      const std::size_t copy_count =
          std::min(static_cast<std::size_t>(n), max_avail);
      Memory<T> new_mem = allocateLike(memory_, n);
      T *dst            = new_mem.write(MemoryClass::HOST, n);
      if (dst != nullptr) {
        std::memmove(dst, src, copy_count * sizeof(T));
      }
      memory_ = std::move(new_mem);
      resetGuardCounter();
      size_ = n;
      return;
    }
    setSize(n);
    if (size_ == n && n > 0) {
      T *p = acquireWrite(MemorySide::HOST, size_);
      if (p != nullptr) [[likely]] {
        std::memmove(p, src, static_cast<std::size_t>(n) * sizeof(T));
      }
    }
  }

  void assign(const T *src) { assign(src, size_); }

  template <std::ranges::sized_range R>
    requires std::convertible_to<std::ranges::range_value_t<R>, T>
  void assign(R &&range) {
    if (!ensureNoActiveGuards("assign(range)")) {
      return;
    }
    const auto count = std::ranges::size(range);
    if (std::cmp_greater(count, std::numeric_limits<int>::max())) [[unlikely]] {
      vfemError("Array::assign(range): size exceeds maximum int");
      return;
    }
    const int n = static_cast<int>(count);
    if (n == 0) {
      setSize(0);
      return;
    }
    setSize(n);
    if (size_ == n && n > 0) {
      T *p = acquireWrite(MemorySide::HOST, size_);
      if (p != nullptr) [[likely]] {
        if constexpr (std::ranges::contiguous_range<R> &&
                      std::is_trivially_copyable_v<T>) {
          std::memmove(p, std::ranges::data(range),
                       static_cast<std::size_t>(n) * sizeof(T));
        } else {
          std::ranges::copy(range, p);
        }
      }
    }
  }

  void copyFromHost(const T *src, int n) {
    if (n < 0 || n > size_) [[unlikely]] {
      vfemError("Array::copyFromHost: bad n");
      return;
    }
    if (n > 0 && src != nullptr) {
      T *p = (n == size_) ? acquireWrite(MemorySide::HOST, size_)
                          : acquireRW(MemorySide::HOST, size_);
      if (p != nullptr) [[likely]] {
        std::memmove(p, src, static_cast<std::size_t>(n) * sizeof(T));
      }
    }
  }

  void copyToHost(T *dst, int n) const {
    if (n < 0 || n > size_) [[unlikely]] {
      vfemError("Array::copyToHost: bad n");
      return;
    }
    if (n > 0 && dst != nullptr) {
      const T *p = acquireRead(MemorySide::HOST, n);
      if (p != nullptr) [[likely]] {
        std::memmove(dst, p, static_cast<std::size_t>(n) * sizeof(T));
      }
    }
  }

  void copyFrom(const T *src) { copyFromHost(src, size_); }
  void copyTo(T *dst) const { copyToHost(dst, size_); }

  void copy(Array &out) const {
    if (this == &out) [[unlikely]] {
      return;
    }
    if (!out.ensureNoActiveGuards("copy")) {
      return;
    }
    if (size_ == 0) {
      out.setSize(0);
      return;
    }
    if (memory_.deviceIsValid() && memory_.useDevice()) {
      if (out.capacity() < size_ ||
          out.memory_.getDeviceMemType() != memory_.getDeviceMemType()) {
        out.setSize(size_, memory_.getDeviceMemType());
      } else {
        out.setSize(size_);
      }
      out.memory_.useDevice(true);
      const T *d_src = acquireRead(MemorySide::DEVICE, size_);
      T *d_dst       = out.acquireWrite(MemorySide::DEVICE, size_);
      if (d_src != nullptr && d_dst != nullptr) [[likely]] {
        if (!MemoryManager::get().copy(d_dst, out.memory_.getDeviceMemType(),
                                       d_src, memory_.getDeviceMemType(),
                                       byteSize())) {
          vfemError("Array::copy: device-to-device copy failed");
        }
        return;
      }
    }
    const T *src = acquireRead(MemorySide::HOST, size_);
    if (src != nullptr) [[likely]] {
      out.assign(src, size_);
    } else {
      vfemError("Array::copy: source read acquisition failed");
    }
  }

  void getSubArray(int offset, int n, Array<T> &out) const {
    if (offset < 0 || n < 0 || offset > size_ || n > size_ - offset)
        [[unlikely]] {
      vfemError("Array::getSubArray: range out of bounds");
      return;
    }
    if (this == &out) [[unlikely]] {
      Array<T> tmp;
      getSubArray(offset, n, tmp);
      out = std::move(tmp);
      return;
    }
    if (!out.ensureNoActiveGuards("getSubArray")) {
      return;
    }
    out.setSize(n);
    if (n > 0 && out.size_ == n) {
      const T *src = acquireRead(MemorySide::HOST, size_);
      T *dst       = out.acquireWrite(MemorySide::HOST, n);
      if (src != nullptr && dst != nullptr) [[likely]] {
        std::memmove(dst, src + offset,
                     static_cast<std::size_t>(n) * sizeof(T));
      }
    }
  }

  // Dynamic insertion/deletion, query specification, in-place algorithms,
  // ownership control, and state pass-through.

  int append(const T &v) {
    if (!ensureNoActiveGuards("append")) {
      return size_;
    }
    if (size_ == std::numeric_limits<int>::max()) [[unlikely]] {
      vfemError("Array::append: size overflow");
      return size_;
    }
    const int old = size_;
    const T val   = v;
    resize(old + 1);
    if (size_ != old + 1) {
      return size_;
    }
    T *p = (old == 0) ? acquireWrite(MemorySide::HOST, size_)
                      : acquireRW(MemorySide::HOST, size_);
    if (p != nullptr) [[likely]] {
      p[old] = val;
    }
    return size_;
  }

  void pushBack(const T &v) { append(v); }

  // Contiguous range insertion, self-aliasing staging resolution,
  // geometric buffer reallocation, and memory state synchronization.
  int append(const T *src, int n) {
    if (n < 0) [[unlikely]] {
      vfemError("Array::append: negative size");
      return size_;
    }
    if (n == 0) {
      return size_;
    }
    if (src == nullptr) [[unlikely]] {
      vfemError("Array::append: null source pointer");
      return size_;
    }
    if (!ensureNoActiveGuards("append(ptr)")) {
      return size_;
    }
    const int old = size_;
    if (old > std::numeric_limits<int>::max() - n) [[unlikely]] {
      vfemError("Array::append: size overflow");
      return size_;
    }
    const T *current       = memory_.rawHostPtr();
    const auto src_addr    = reinterpret_cast<std::uintptr_t>(src);
    const auto cur_addr    = reinterpret_cast<std::uintptr_t>(current);
    const bool is_internal = (current != nullptr && src_addr >= cur_addr &&
                              src_addr < cur_addr + byteCapacity());
    if (is_internal && old + n > capacity()) {
      const std::size_t max_avail =
          (cur_addr + byteCapacity() - src_addr) / sizeof(T);
      const std::size_t copy_count =
          std::min(static_cast<std::size_t>(n), max_avail);
      std::vector<T> staging(src, src + copy_count);
      resize(old + n);
      if (size_ == old + n) {
        T *p = (old == 0) ? acquireWrite(MemorySide::HOST, size_)
                          : acquireRW(MemorySide::HOST, size_);
        if (p != nullptr) [[likely]] {
          std::memcpy(p + old, staging.data(), copy_count * sizeof(T));
        }
      }
      return size_;
    }
    resize(old + n);
    if (size_ == old + n) {
      T *p = (old == 0) ? acquireWrite(MemorySide::HOST, size_)
                        : acquireRW(MemorySide::HOST, size_);
      if (p != nullptr) [[likely]] {
        std::memmove(p + old, src, static_cast<std::size_t>(n) * sizeof(T));
      }
    }
    return size_;
  }

  int append(const Array &other) {
    if (other.empty()) {
      return size_;
    }
    if (this == &other) [[unlikely]] {
      Array tmp(other);
      return append(tmp.hostReadPtr(), tmp.size());
    }
    const T *src = other.acquireRead(MemorySide::HOST, other.size());
    if (src == nullptr) {
      return size_;
    }
    return append(src, other.size());
  }

  template <std::ranges::sized_range R>
    requires std::convertible_to<std::ranges::range_value_t<R>, T>
  int appendrange(R &&range) {
    const auto count = std::ranges::size(range);
    if (count == 0) {
      return size_;
    }
    if (std::cmp_greater(count, std::numeric_limits<int>::max() - size_))
        [[unlikely]] {
      vfemError("Array::appendRange: size overflow");
      return size_;
    }
    const int n = static_cast<int>(count);
    if constexpr (std::ranges::contiguous_range<R> &&
                  std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>,
                               T>) {
      return append(std::ranges::data(range), n);
    } else {
      if (!ensureNoActiveGuards("appendRange")) {
        return size_;
      }
      const int old = size_;
      resize(old + n);
      if (size_ == old + n) {
        T *p = (old == 0) ? acquireWrite(MemorySide::HOST, size_)
                          : acquireRW(MemorySide::HOST, size_);
        if (p != nullptr) [[likely]] {
          std::ranges::copy(range, p + old);
        }
      }
      return size_;
    }
  }

  void popBack() {
    if (!ensureNoActiveGuards("popBack")) {
      return;
    }
    if (size_ > 0) {
      --size_;
    }
  }

  [[nodiscard]] int find(const T &v) const
    requires std::equality_comparable<T>
  {
    auto s  = view();
    auto it = std::ranges::find(s, v);
    return it == s.end() ? -1 : static_cast<int>(it - s.begin());
  }

  [[nodiscard]] int findSorted(const T &v) const
    requires std::totally_ordered<T>
  {
    auto s  = view();
    auto it = std::ranges::lower_bound(s, v);
    if (it == s.end() || !(*it == v)) {
      return -1;
    }
    return static_cast<int>(it - s.begin());
  }

  [[nodiscard]] bool isSorted() const
    requires std::totally_ordered<T>
  {
    if (size_ <= 1) {
      return true;
    }
    auto s = view();
    return !s.empty() && std::ranges::is_sorted(s);
  }

  [[nodiscard]] bool isConstant() const
    requires std::equality_comparable<T>
  {
    if (size_ <= 1) {
      return true;
    }
    auto view_ = view();
    if (view_.empty()) [[unlikely]] {
      return false;
    }
    const T first = view_[0];
    return std::ranges::all_of(view_.subspan(1),
                               [first](const T &v) { return v == first; });
  }

  [[nodiscard]] int insertUnique(const T &v)
    requires std::equality_comparable<T>
  {
    const auto s = view();
    if (size_ > 0 && s.empty()) {
      return -1;
    }
    for (int it = 0; it < static_cast<int>(s.size()); ++it) {
      if (s[static_cast<std::size_t>(it)] == v) {
        return it;
      }
    }

    const int old_size = size_;
    const int new_size = append(v);
    if (new_size == old_size) [[unlikely]] {
      return -1;
    }
    return new_size - 1;
  }

  [[nodiscard]] int unionWith(const T &v)
    requires std::equality_comparable<T>
  {
    return insertUnique(v);
  }

  void eraseFirst(const T &v)
    requires std::equality_comparable<T>
  {
    if (size_ == 0) {
      return;
    }
    if (!ensureNoActiveGuards("eraseFirst")) {
      return;
    }
    const T val = v;
    T *p        = acquireRW(MemorySide::HOST, size_);
    if (p == nullptr) {
      return;
    }
    for (int it = 0; it < size_; ++it) {
      if (p[it] == val) {
        std::memmove(p + it, p + it + 1,
                     static_cast<std::size_t>(size_ - it - 1) * sizeof(T));
        --size_;
        return;
      }
    }
  }

  void eraseAt(const std::vector<int> &indices) {
    if (indices.empty() || size_ == 0) {
      return;
    }
    if (!ensureNoActiveGuards("eraseAt")) {
      return;
    }
    std::vector<int> sorted(indices);
    std::ranges::sort(sorted);
    auto [first_dup, last_dup] = std::ranges::unique(sorted);
    sorted.erase(first_dup, last_dup);
    if (sorted.front() < 0 || sorted.back() >= size_) [[unlikely]] {
      vfemError("Array::eraseAt: index out of bounds");
      return;
    }
    T *p = acquireRW(MemorySide::HOST, size_);
    if (p == nullptr) {
      return;
    }
    const int count = static_cast<int>(sorted.size());
    int rm          = 1;
    for (int i = sorted[0] + 1; i < size_; ++i) {
      if (rm < count && i == sorted[rm]) {
        ++rm;
      } else {
        p[i - rm] = p[i];
      }
    }
    size_ -= rm;
  }

  void eraseAt(const Array<int> &indices) {
    if (indices.empty() || size_ == 0) {
      return;
    }
    auto s = indices.view();
    if (s.empty()) [[unlikely]] {
      return;
    }
    std::vector<int> v(s.begin(), s.end());
    eraseAt(v);
  }

  void eraseAll() {
    if (!ensureNoActiveGuards("eraseAll")) {
      return;
    }
    memory_.reset();
    resetGuardCounter();
    size_ = 0;
  }

  [[nodiscard]] T max() const
    requires std::totally_ordered<T>
  {
    if (size_ == 0) [[unlikely]] {
      vfemError("Array::max empty");
      return T{};
    }
    auto s = view();
    if (s.empty()) [[unlikely]] {
      return T{};
    }
    return *std::ranges::max_element(s);
  }

  [[nodiscard]] T min() const
    requires std::totally_ordered<T>
  {
    if (size_ == 0) [[unlikely]] {
      vfemError("Array::min empty");
      return T{};
    }
    auto s = view();
    if (s.empty()) [[unlikely]] {
      return T{};
    }
    return *std::ranges::min_element(s);
  }

  [[nodiscard]] T sum() const
    requires requires(T a, const T &b) { a += b; }
  {
    if (size_ == 0) [[unlikely]] {
      return T{};
    }
    auto g = hostRead();
    if (g.empty()) [[unlikely]] {
      return T{};
    }
    T res{};
    const T *ptr = g.data();
    const int n  = g.size();
    for (int it = 0; it < n; ++it) {
      res += ptr[it];
    }
    return res;
  }

  void sort()
    requires std::totally_ordered<T>
  {
    if (size_ <= 1) {
      return;
    }
    if (!ensureNoActiveGuards("sort")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::sort: uninitialized array");
      return;
    }
    auto s = mutableView();
    if (!s.empty()) [[likely]] {
      std::ranges::sort(s);
    }
  }

  template <typename Compare>
    requires std::sortable<T *, Compare>
  void sort(Compare cmp) {
    if (size_ <= 1) {
      return;
    }
    if (!ensureNoActiveGuards("sort")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::sort: uninitialized array");
      return;
    }
    auto s = mutableView();
    if (!s.empty()) [[likely]] {
      std::ranges::sort(s, cmp);
    }
  }

  void unique()
    requires std::equality_comparable<T>
  {
    if (size_ <= 1) {
      return;
    }
    if (!ensureNoActiveGuards("unique")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::unique: uninitialized array");
      return;
    }
    auto s = mutableView();
    if (s.empty()) [[unlikely]] {
      return;
    }
    auto result = std::ranges::unique(s);
    size_       = static_cast<int>(result.begin() - s.begin());
  }

  void partialSum() {
    if (size_ <= 1) {
      return;
    }
    if (!ensureNoActiveGuards("partialSum")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::partialSum: uninitialized array");
      return;
    }
    auto s = mutableView();
    if (s.empty()) [[unlikely]] {
      std::partial_sum(s.begin(), s.end(), s.begin());
    }
  }

  void abs()
    requires(!std::same_as<std::remove_cv_t<T>, bool> &&
             (std::floating_point<T> || std::integral<T> ||
              requires(const T &v) {
                { v < T{} } -> std::convertible_to<bool>;
                { -v } -> std::convertible_to<T>;
              }))
  {
    if (!ensureNoActiveGuards("abs")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::abs: uninitialized array");
      return;
    }
    if constexpr (std::unsigned_integral<T>) {
      return;
    } else {
      T *p = acquireRW(MemorySide::HOST, size_, false);
      if (p == nullptr) [[unlikely]] {
        return;
      }
      for (int i = 0; i < size_; ++i) {
        if constexpr (std::floating_point<T> || std::signed_integral<T>) {
          p[i] = static_cast<T>(std::abs(p[i]));
        } else {
          const T v = p[i];
          p[i]      = (v < T{}) ? static_cast<T>(-v) : v;
        }
      }
    }
  }

  template <typename I>
    requires PermutationIndices<I> && std::default_initializable<T>
  void permuteInPlace(const I &indices) {
    using Idx = permute_index_t<I>;
    if (std::cmp_not_equal(indices.size(), size_)) [[unlikely]] {
      vfemError("Array::permuteInPlace: indices size mismatch");
      return;
    }
    if (size_ == 0 || !ensureNoActiveGuards("permuteInPlace")) {
      return;
    }
    if (isUnintialized()) [[unlikely]] {
      vfemError("Array::permuteInPlace: uninitialized array");
      return;
    }
    const int n  = size_;
    auto permute = [&](const Idx *__restrict__ p) {
      if (p == nullptr) [[unlikely]] {
        return;
      }
      if constexpr (std::same_as<Idx, T>) {
        const T *base = memory_.rawHostPtr();
        if (base != nullptr && std::less<>{}(p, base + capacity()) &&
            std::less<>{}(base, p + n)) [[unlikely]] {
          vfemError("Array::permuteInPlace: indices alias this array");
          return;
        }
      }
      if (static_cast<long long>(n) - 1 > std::numeric_limits<Idx>::max())
          [[unlikely]] {
        vfemError("Array::permuteInPlace: index type too narrow");
        return;
      }
      using U = std::make_unsigned_t<Idx>;
      std::vector<std::uint64_t> seen((static_cast<std::size_t>(n) + 63U) >>
                                      6U);
      for (int i = 0; i < n; ++i) {
        const U k = static_cast<U>(p[i]);
        if (k >= static_cast<U>(n) || ((seen[k >> 6U] >> (k & 63U)) & 1U) != 0U)
            [[unlikely]] {
          vfemError(
              "Array::permuteInPlace: indices is not a permutation of [0, n)");
          return;
        }
        seen[k >> 6U] |= std::uint64_t{1} << (k & 63U);
      }
      auto scratch =
          std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(n));
      T *__restrict__ a = acquireRW(MemorySide::HOST, n, false);
      if (a == nullptr) [[unlikely]] {
        return;
      }
      std::memcpy(scratch.get(), a, static_cast<std::size_t>(n) * sizeof(T));
      const T *__restrict__ src = scratch.get();
      // #ifdef VFEM_USE_OPENMP
      // #pragma omp parallel for simd schedule(static) if (n >= (1 << 16))
      // #endif
      for (int i = 0; i < n; ++i) {
        a[i] = src[p[i]];
      }
    };
    if constexpr (std::same_as<I, Array<Idx>>) {
      if (indices.isUnintialized()) [[unlikely]] {
        vfemError("Array::permuteInPlace: uninitialized indices");
        return;
      }
      auto g = indices.hostRead();
      permute(g.data());
    } else {
      permute(std::ranges::data(indices));
    }
  }

  template <typename I>
    requires(!PermutationIndices<I>) && requires(const I &idx) {
      { idx.size() } -> std::integral;
      { idx[0] } -> std::convertible_to<int>;
    }
  void permute(const I &indices) {
    if (std::cmp_not_equal(indices.size(), size_)) [[unlikely]] {
      vfemError("Array::permute: indices size mismatch");
      return;
    }
    if (size_ <= 1) {
      return;
    }
    std::vector<int> copy(static_cast<std::size_t>(size_));
    for (int i = 0; i < size_; ++i) {
      copy[i] = static_cast<int>(indices[i]);
    }
    permuteInPlace(copy);
  }

  template <typename I>
    requires PermutationIndices<I> && std::default_initializable<T>
  void permute(const I &indices) {
    permuteInPlace(indices);
  }

  [[nodiscard]] bool ownsData() const noexcept {
    return memory_.ownsHostPtr() || memory_.ownsDevicePtr();
  }
};

template <ArrayElement T> void swap(Array<T> &a, Array<T> &b) noexcept {
  a.swap(b);
}

template <ArrayElement T>
void swap(Matrix<T> &a, Matrix<T> &b) noexcept {
  a.swap(b);
}
template <ArrayElement T>
void swap(Tensor<T> & /*a*/, Tensor<T> & /*b*/) noexcept {}
template <typename T>
void swap(BlockArray<T> & /*a*/, BlockArray<T> & /*b*/) noexcept {}

template <ArrayElement T> class Matrix {

  Array<T> data_;
  int cols_{0};
  int rows_{0};

  static bool validShape(int rows, int cols) noexcept {
    return rows >= 0 && cols >= 0 &&
           (rows == 0 || cols <= std::numeric_limits<int>::max() / rows);
  }

public:
  using value_type      = T;
  using size_type       = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference       = T &;
  using const_reference = const T &;
  using pointer         = T *;
  using const_pointer   = const T *;

  Matrix() noexcept     = default;

  explicit Matrix(int s) { setSize(s, s); }
  Matrix(int rows, int cols) { setSize(rows, cols); }
  Matrix(int rows, int cols, MemType mt) { setSize(rows, cols, mt); }

  Matrix(T *data, int rows, int cols, MemType mt = MemType::HOST,
         bool own = false) {
    useExternalData(data, rows, cols, mt, own);
  }

  Matrix(const Matrix &other) : data_(other.data_) {
    if (other.data_.size() == 0 || data_.size() == other.data_.size())
        [[likely]] {
      rows_ = other.rows_;
      cols_ = other.cols_;
    }
  }

  Matrix(Matrix &&other) noexcept
      : data_(std::move(other.data_)), cols_(other.cols_), rows_(other.rows_) {
    other.rows_ = 0;
    other.cols_ = 0;
  }

  Matrix &operator=(const Matrix &other) {
    if (this != &other) {
      if (!data_.ensureNoActiveGuards("Matrix::operator=(const Matrix&)")) {
        return *this;
      }
      Matrix tmp(other);
      if (tmp.data_.size() != other.data_.size()) {
        return *this;
      }
      data_.swap(tmp.data_);
      std::swap(rows_, tmp.rows_);
      std::swap(cols_, tmp.cols_);
    }
    return *this;
  }

  Matrix &operator=(Matrix &&other) {
    if (this != &other) {
      if (!data_.ensureNoActiveGuards("Matrix::operator=(Matrix&&)") ||
          !other.data_.ensureNoActiveGuards(
              "Matrix::operator=(Matrix&&) source")) {
        return *this;
      }
      data_       = std::move(other.data_);
      rows_       = other.rows_;
      cols_       = other.cols_;
      other.rows_ = 0;
      other.cols_ = 0;
    }
    return *this;
  }

  void setSize(int rows, int cols, MemType mt = MemType::HOST) {
    if (!validShape(rows, cols)) [[unlikely]] {
      vfemError("Matrix::setSize: invalid shape or size overflow");
      return;
    }
    if (!data_.ensureNoActiveGuards("Matrix::setSize")) {
      return;
    }
    const int total = rows * cols;
    data_.resize(total, mt);
    if (data_.size() != total) [[unlikely]] {
      return;
    }
    rows_ = rows;
    cols_ = cols;
  }

  void useExternalData(T *d, int rows, int cols, MemType mt = MemType::HOST,
                       bool own = false) {
    if (!validShape(rows, cols)) [[unlikely]] {
      vfemError("Matrix::useExternalData: invalid shape");
      return;
    }
    if (!data_.ensureNoActiveGuards("Matrix::useExternalData")) {
      return;
    }
    const int total = rows * cols;
    Array<T> replacement(d, total, mt, own);
    if (replacement.size() != total) [[unlikely]] {
      return;
    }
    data_ = std::move(replacement);
    rows_ = rows;
    cols_ = cols;
  }

  [[nodiscard]] int rows() const noexcept { return rows_; }
  [[nodiscard]] int cols() const noexcept { return cols_; }
  [[nodiscard]] int height() const noexcept { return rows_; }
  [[nodiscard]] int width() const noexcept { return cols_; }
  [[nodiscard]] int size() const noexcept { return data_.size(); }
  [[nodiscard]] int capacity() const noexcept { return data_.capacity(); }
  [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
  [[nodiscard]] std::size_t memoryUsage() const noexcept {
    return data_.memoryUsage();
  }

  [[nodiscard]] T *getData() { return data_.getData(); }
  [[nodiscard]] const T *getData() const { return data_.getData(); }

  [[nodiscard]] auto hostRead() const { return data_.hostRead(); }
  [[nodiscard]] auto hostWrite() { return data_.hostWrite(); }
  [[nodiscard]] auto hostRW() { return data_.hostRW(); }
  [[nodiscard]] auto deviceRead() const { return data_.deviceRead(); }
  [[nodiscard]] auto deviceWrite() { return data_.deviceWrite(); }
  [[nodiscard]] auto deviceRW() { return data_.deviceRW(); }

  T &operator()(int row, int col) {
    VFEM_HOT_ASSERT(row >= 0 && row < rows_ && col >= 0 && col < cols_,
                    "Matrix::operator(): OOB");
    return data_[row + col * rows_];
  }

  const T &operator()(int row, int col) const {
    VFEM_HOT_ASSERT(row >= 0 && row < rows_ && col >= 0 && col < cols_,
                    "Matrix::operator(): OOB");
    return data_[row + col * rows_];
  }

  void swap(Matrix &other) noexcept {
    if (this == &other) {
      return;
    }
    data_.swap(other.data_);
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
  }

  [[nodiscard]] bool ownsData() const noexcept { return data_.ownsData(); }
};

template <ArrayElement T> class Tensor {
public:
private:
};

template <typename T> class BlockArray {
public:
private:
};

} // namespace vfem
#endif // VFEM_ARRAY_HPP
