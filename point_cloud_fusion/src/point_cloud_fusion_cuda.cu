// Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "point_cloud_fusion/point_cloud_fusion_cuda.hpp"

namespace point_cloud_fusion {
namespace cuda {

__device__ inline unsigned int loadUint32Unaligned(const uint8_t* source) {
  unsigned int value = 0;
  uint8_t* destination = reinterpret_cast<uint8_t*>(&value);
  for (int index = 0; index < 4; ++index) destination[index] = source[index];
  return value;
}

__device__ inline void storeUint32Unaligned(uint8_t* destination, unsigned int value) {
  const uint8_t* source = reinterpret_cast<const uint8_t*>(&value);
  for (int index = 0; index < 4; ++index) destination[index] = source[index];
}

template <typename T>
__device__ inline T loadUnaligned(const uint8_t* source, bool bigendian = false) {
  T value{};
  uint8_t* destination = reinterpret_cast<uint8_t*>(&value);
  for (int index = 0; index < static_cast<int>(sizeof(T)); ++index)
    destination[index] = source[bigendian ? sizeof(T) - 1 - index : index];
  return value;
}

template <typename T>
__device__ inline void storeUnaligned(uint8_t* destination, T value) {
  const uint8_t* source = reinterpret_cast<const uint8_t*>(&value);
  for (int index = 0; index < static_cast<int>(sizeof(T)); ++index) destination[index] = source[index];
}

__device__ inline float loadCalibrationValue(const uint8_t* source, int datatype, bool bigendian = false) {
  switch (datatype) {
    case 1:
      return loadUnaligned<signed char>(source, bigendian);
    case 2:
      return loadUnaligned<unsigned char>(source, bigendian);
    case 3:
      return loadUnaligned<short>(source, bigendian);
    case 4:
      return loadUnaligned<unsigned short>(source, bigendian);
    case 5:
      return static_cast<float>(loadUnaligned<int>(source, bigendian));
    case 6:
      return static_cast<float>(loadUnaligned<unsigned int>(source, bigendian));
    case 7:
      return loadUnaligned<float>(source, bigendian);
    case 8:
      return static_cast<float>(loadUnaligned<double>(source, bigendian));
    default:
      return NAN;
  }
}

__device__ inline void storeCalibrationValue(uint8_t* destination, int datatype, float value) {
  switch (datatype) {
    case 1:
      storeUnaligned(destination, static_cast<signed char>(fminf(127.0F, fmaxf(-128.0F, roundf(value)))));
      break;
    case 2:
      storeUnaligned(destination, static_cast<unsigned char>(fminf(255.0F, fmaxf(0.0F, roundf(value)))));
      break;
    case 3:
      storeUnaligned(destination, static_cast<short>(fminf(32767.0F, fmaxf(-32768.0F, roundf(value)))));
      break;
    case 4:
      storeUnaligned(destination, static_cast<unsigned short>(fminf(65535.0F, fmaxf(0.0F, roundf(value)))));
      break;
    case 5:
      storeUnaligned(destination, static_cast<int>(fmin(2147483647.0, fmax(-2147483648.0, round(static_cast<double>(value))))));
      break;
    case 6:
      storeUnaligned(destination, static_cast<unsigned int>(fmin(4294967295.0, fmax(0.0, round(static_cast<double>(value))))));
      break;
    case 7:
      storeUnaligned(destination, value);
      break;
    case 8:
      storeUnaligned(destination, static_cast<double>(value));
      break;
  }
}

__global__ void packPointCloudKernel(const uint8_t* source,
                                     uint8_t* destination,
                                     size_t count,
                                     size_t source_step,
                                     size_t destination_step,
                                     const uint8_t* point_template,
                                     const CudaFieldCopy* copies,
                                     int copy_count,
                                     const CudaFieldConversion* conversions,
                                     int conversion_count) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const uint8_t* input = source + index * source_step;
  uint8_t* output = destination + index * destination_step;
  for (size_t byte = 0; byte < destination_step; ++byte) output[byte] = point_template[byte];
  for (int i = 0; i < copy_count; ++i) {
    const auto& copy = copies[i];
    for (int byte = 0; byte < copy.size; ++byte) output[copy.dst_offset + byte] = input[copy.src_offset + byte];
  }
  for (int i = 0; i < conversion_count; ++i) {
    const auto& conversion = conversions[i];
    float value = loadCalibrationValue(input + conversion.src_offset, conversion.src_datatype, conversion.src_bigendian);
    if (!isfinite(value)) {
      if (conversion.nonfinite_to_nan)
        value = NAN;
      else if (conversion.dst_datatype != 7 && conversion.dst_datatype != 8)
        value = 0.0F;
    }
    uint8_t* field = output + conversion.dst_offset;
    storeCalibrationValue(field, conversion.dst_datatype, value);
    if (conversion.dst_bigendian) {
      const int datatype = conversion.dst_datatype;
      const int size = datatype <= 2 ? 1 : datatype <= 4 ? 2 : datatype == 8 ? 8 : 4;
      for (int byte = 0; byte < size / 2; ++byte) {
        const uint8_t temporary = field[byte];
        field[byte] = field[size - 1 - byte];
        field[size - 1 - byte] = temporary;
      }
    }
  }
}

__device__ inline float applyCalibration(const CloudMetadata& meta, float value) {
  const int count = meta.calibration_knot_count;
  if (count < 2 || !isfinite(value)) return value;
  if (value <= meta.calibration_source[0]) return meta.calibration_target[0];
  if (value >= meta.calibration_source[count - 1]) return meta.calibration_target[count - 1];
  int lower = 0;
  int upper = count - 1;
  while (upper - lower > 1) {
    const int middle = (lower + upper) / 2;
    if (value < meta.calibration_source[middle])
      upper = middle;
    else
      lower = middle;
  }
  const float span = meta.calibration_source[upper] - meta.calibration_source[lower];
  if (span <= 0.0F) return meta.calibration_target[upper];
  const float alpha = (value - meta.calibration_source[lower]) / span;
  return meta.calibration_target[lower] + alpha * (meta.calibration_target[upper] - meta.calibration_target[lower]);
}

__device__ inline void transformPointInterpolated(const CloudMetadata& meta,
                                                  unsigned int time_offset,
                                                  float x,
                                                  float y,
                                                  float z,
                                                  float& transformed_x,
                                                  float& transformed_y,
                                                  float& transformed_z) {
  const float alpha =
      meta.max_time_offset > 0 ? fminf(1.0F, static_cast<float>(time_offset) / static_cast<float>(meta.max_time_offset)) : 0.0F;
  const float inverse_alpha = 1.0F - alpha;
  float qx = inverse_alpha * meta.start_quaternion[0] + alpha * meta.end_quaternion[0];
  float qy = inverse_alpha * meta.start_quaternion[1] + alpha * meta.end_quaternion[1];
  float qz = inverse_alpha * meta.start_quaternion[2] + alpha * meta.end_quaternion[2];
  float qw = inverse_alpha * meta.start_quaternion[3] + alpha * meta.end_quaternion[3];
  const float inverse_norm = rsqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
  qx *= inverse_norm;
  qy *= inverse_norm;
  qz *= inverse_norm;
  qw *= inverse_norm;

  const float tx = 2.0F * (qy * z - qz * y);
  const float ty = 2.0F * (qz * x - qx * z);
  const float tz = 2.0F * (qx * y - qy * x);
  transformed_x = x + qw * tx + (qy * tz - qz * ty) + inverse_alpha * meta.start_translation[0] + alpha * meta.end_translation[0];
  transformed_y = y + qw * ty + (qz * tx - qx * tz) + inverse_alpha * meta.start_translation[1] + alpha * meta.end_translation[1];
  transformed_z = z + qw * tz + (qx * ty - qy * tx) + inverse_alpha * meta.start_translation[2] + alpha * meta.end_translation[2];
}

// Fused kernel: Transform, Check, and Append using Atomic Counter with Strided
// Sampling
__global__ void fusedTransformKernel(const uint8_t* input_points,
                                     uint8_t* output_buffer,
                                     unsigned int* global_count,
                                     const CloudMetadata* metadata,
                                     const CudaFieldCopy* copy_plan,
                                     int num_copy_ops,
                                     int num_slots,
                                     int slot_size_points,
                                     int input_point_step,
                                     int output_point_step,
                                     int src_x_offset,
                                     int src_y_offset,
                                     int src_z_offset,
                                     int dst_x_offset,
                                     int dst_y_offset,
                                     int dst_z_offset,
                                     int dst_time_offset,
                                     float x_min,
                                     float x_max,
                                     float y_min,
                                     float y_max,
                                     float z_min,
                                     float z_max,
                                     int range_enable) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int slot_idx = idx / slot_size_points;

  if (slot_idx >= num_slots) return;

  int sample_idx = idx % slot_size_points;  // Which sample within this slot (0 to num_samples-1)

  const CloudMetadata& meta = metadata[slot_idx];

  // Check if this thread should process a sample
  if (sample_idx >= meta.num_samples) return;

  // Compute source point index using strided sampling for uniform spatial
  // distribution stride >= 1.0, and we clamp to avoid out-of-bounds
  int source_idx = min(static_cast<int>(sample_idx * meta.stride), meta.num_points - 1);

  // Compute actual position in input buffer (slot_idx * slot_size + source_idx)
  int input_idx = slot_idx * slot_size_points + source_idx;

  const uint8_t* point_ptr = input_points + input_idx * input_point_step;

  float x, y, z;
  // Load XYZ (vectorized if possible)
  if (src_x_offset == 0 && src_y_offset == 4 && src_z_offset == 8 && input_point_step >= 16 &&
      (reinterpret_cast<uintptr_t>(point_ptr) % 16 == 0)) {
    float4 p = *reinterpret_cast<const float4*>(point_ptr);
    x = p.x;
    y = p.y;
    z = p.z;
  } else {
    // Safe unaligned load
    uint8_t* x_dst = reinterpret_cast<uint8_t*>(&x);
    uint8_t* y_dst = reinterpret_cast<uint8_t*>(&y);
    uint8_t* z_dst = reinterpret_cast<uint8_t*>(&z);
    const uint8_t* x_src = point_ptr + src_x_offset;
    const uint8_t* y_src = point_ptr + src_y_offset;
    const uint8_t* z_src = point_ptr + src_z_offset;

    for (int k = 0; k < 4; ++k) x_dst[k] = x_src[k];
    for (int k = 0; k < 4; ++k) y_dst[k] = y_src[k];
    for (int k = 0; k < 4; ++k) z_dst[k] = z_src[k];
  }

  // Skip invalid points
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return;

  const unsigned int time_offset =
      meta.motion_compensation && meta.time_offset >= 0 ? loadUint32Unaligned(point_ptr + meta.time_offset) : 0;
  const auto& object = meta.object_motion;
  if (object.velocity_offset >= 0 &&
      (object.invalid_flags_offset < 0 ||
       (loadUint32Unaligned(point_ptr + object.invalid_flags_offset) & object.invalid_flags_mask) == 0U)) {
    const float velocity = loadCalibrationValue(point_ptr + object.velocity_offset, object.velocity_datatype);
    compensateObjectMotion(object, velocity, time_offset, x, y, z);
  }

  float transformed_x, transformed_y, transformed_z;

  if (meta.motion_compensation) {
    transformPointInterpolated(meta, time_offset, x, y, z, transformed_x, transformed_y, transformed_z);
  } else if (meta.apply_transform) {
    transformed_x = meta.rotation[0] * x + meta.rotation[1] * y + meta.rotation[2] * z + meta.translation[0];
    transformed_y = meta.rotation[3] * x + meta.rotation[4] * y + meta.rotation[5] * z + meta.translation[1];
    transformed_z = meta.rotation[6] * x + meta.rotation[7] * y + meta.rotation[8] * z + meta.translation[2];
  } else {
    transformed_x = x;
    transformed_y = y;
    transformed_z = z;
  }

  if (range_enable) {
    if (transformed_x < x_min || transformed_x > x_max || transformed_y < y_min || transformed_y > y_max ||
        transformed_z < z_min || transformed_z > z_max)
      return;
  }

  // Atomic append
  unsigned int out_idx = atomicAdd(global_count, 1);

  uint8_t* dest_ptr = output_buffer + out_idx * output_point_step;

  // Copy fields based on plan (safe unaligned copy)
  for (int i = 0; i < num_copy_ops; ++i) {
    const CudaFieldCopy& op = copy_plan[i];
    const uint8_t* src = point_ptr + op.src_offset;
    uint8_t* dst = dest_ptr + op.dst_offset;

    for (int k = 0; k < op.size; ++k) {
      dst[k] = src[k];
    }
  }

  if (meta.calibration_knot_count >= 2 && meta.calibration_source_offset >= 0 && meta.calibration_destination_offset >= 0) {
    const float value = loadCalibrationValue(point_ptr + meta.calibration_source_offset, meta.calibration_source_datatype);
    if (isfinite(value)) {
      storeCalibrationValue(dest_ptr + meta.calibration_destination_offset, meta.calibration_destination_datatype,
                            applyCalibration(meta, value));
    }
  }

  // Safe unaligned store for XYZ
  const uint8_t* x_src = reinterpret_cast<const uint8_t*>(&transformed_x);
  const uint8_t* y_src = reinterpret_cast<const uint8_t*>(&transformed_y);
  const uint8_t* z_src = reinterpret_cast<const uint8_t*>(&transformed_z);
  uint8_t* x_dst = dest_ptr + dst_x_offset;
  uint8_t* y_dst = dest_ptr + dst_y_offset;
  uint8_t* z_dst = dest_ptr + dst_z_offset;

  for (int k = 0; k < 4; ++k) x_dst[k] = x_src[k];
  for (int k = 0; k < 4; ++k) y_dst[k] = y_src[k];
  for (int k = 0; k < 4; ++k) z_dst[k] = z_src[k];

  if (dst_time_offset >= 0 && meta.time_offset >= 0) {
    unsigned int output_time = 0;
    if (!meta.motion_compensation) {
      const long long rebased =
          meta.time_rebase_units + static_cast<long long>(loadUint32Unaligned(point_ptr + meta.time_offset));
      output_time = rebased <= 0 ? 0U : rebased >= 0xFFFFFFFFLL ? 0xFFFFFFFFU : static_cast<unsigned int>(rebased);
    }
    storeUint32Unaligned(dest_ptr + dst_time_offset, output_time);
  }
}

// Helper function to check CUDA errors (for functions that can return bool)
#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t error = call;                                                                      \
    if (error != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

// Helper macro for CUDA errors in constructors (throws exception)
#define CUDA_CHECK_THROW(call)                                                                                          \
  do {                                                                                                                  \
    cudaError_t error = call;                                                                                           \
    if (error != cudaSuccess) {                                                                                         \
      char error_msg[256];                                                                                              \
      snprintf(error_msg, sizeof(error_msg), "CUDA error at %s:%d: %s", __FILE__, __LINE__, cudaGetErrorString(error)); \
      throw std::runtime_error(error_msg);                                                                              \
    }                                                                                                                   \
  } while (0)

/** @brief Reduce every measured UINT32 timestamp, including records with invalid XYZ. */
__global__ void maximumPointTimeKernel(
    const uint8_t* points, size_t count, size_t point_step, int offset, unsigned int* maximum) {
  __shared__ unsigned int values[256];
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned int value = index < count ? loadUint32Unaligned(points + index * point_step + offset) : 0U;
  values[threadIdx.x] = value;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) values[threadIdx.x] = max(values[threadIdx.x], values[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(maximum, values[0]);
}

CudaTransformContext::CudaTransformContext()
    : d_input_points_(nullptr),
      d_accumulated_buffer_(nullptr),
      d_global_count_(nullptr),
      d_cloud_metadata_(nullptr),
      d_copy_plan_(nullptr),
      h_global_count_pinned_(nullptr),
      h_cloud_metadata_pinned_(nullptr),
      stream_(nullptr),
      input_capacity_(0),
      output_capacity_(0),
      current_input_point_step_(0),
      current_output_point_step_(0),
      slot_size_points_(0),
      num_slots_(0),
      metadata_capacity_(0),
      copy_plan_capacity_(0),
      current_src_x_offset_(0),
      current_src_y_offset_(0),
      current_src_z_offset_(0),
      current_dst_x_offset_(0),
      current_dst_y_offset_(0),
      current_dst_z_offset_(0),
      current_dst_time_offset_(-1),
      current_x_min_(-INFINITY),
      current_x_max_(INFINITY),
      current_y_min_(-INFINITY),
      current_y_max_(INFINITY),
      current_z_min_(-INFINITY),
      current_z_max_(INFINITY),
      current_range_enable_(false),
      num_copy_ops_(0) {
  CUDA_CHECK_THROW(cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&stream_)));
  CUDA_CHECK_THROW(cudaMallocHost(&h_global_count_pinned_, sizeof(unsigned int)));
  CUDA_CHECK_THROW(cudaMalloc(&d_global_count_, sizeof(unsigned int)));
}

CudaTransformContext::~CudaTransformContext() {
  cleanup();
  if (h_global_count_pinned_) cudaFreeHost(h_global_count_pinned_);
  if (h_cloud_metadata_pinned_) cudaFreeHost(h_cloud_metadata_pinned_);
  if (d_global_count_) cudaFree(d_global_count_);
  if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

void CudaTransformContext::cleanup() {
  if (stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
  if (d_maximum_times_) cudaFree(d_maximum_times_);
  if (h_maximum_times_pinned_) cudaFreeHost(h_maximum_times_pinned_);
  d_maximum_times_ = h_maximum_times_pinned_ = nullptr;
  maximum_times_capacity_ = 0;
  if (d_raw_input_) cudaFree(d_raw_input_);
  if (d_packing_copies_) cudaFree(d_packing_copies_);
  if (d_packing_conversions_) cudaFree(d_packing_conversions_);
  if (d_point_template_) cudaFree(d_point_template_);
  d_raw_input_ = d_packing_copies_ = d_packing_conversions_ = d_point_template_ = nullptr;
  raw_input_capacity_ = packing_copies_capacity_ = packing_conversions_capacity_ = point_template_capacity_ = 0;
  if (d_input_points_) {
    cudaFree(d_input_points_);
    d_input_points_ = nullptr;
  }
  if (d_accumulated_buffer_) {
    cudaFree(d_accumulated_buffer_);
    d_accumulated_buffer_ = nullptr;
  }
  if (d_cloud_metadata_) {
    cudaFree(d_cloud_metadata_);
    d_cloud_metadata_ = nullptr;
  }
  if (d_copy_plan_) {
    cudaFree(d_copy_plan_);
    d_copy_plan_ = nullptr;
  }
  input_capacity_ = 0;
  output_capacity_ = 0;
  metadata_capacity_ = 0;
  copy_plan_capacity_ = 0;
}

bool CudaTransformContext::ensureInputCapacity(size_t num_points) {
  if (num_points == 0) return true;  // Nothing to allocate
  if (num_points <= input_capacity_ && d_input_points_) return true;

  if (d_input_points_) cudaFree(d_input_points_);

  size_t new_cap = num_points + num_points / 2;
  size_t bytes = new_cap * current_input_point_step_;

  if (bytes == 0) {
    fprintf(stderr,
            "ERROR: Trying to allocate 0 bytes for input buffer (new_cap=%zu, "
            "point_step=%zu)\n",
            new_cap, current_input_point_step_);
    return false;
  }

  CUDA_CHECK(cudaMalloc(&d_input_points_, bytes));

  input_capacity_ = new_cap;
  return true;
}

bool CudaTransformContext::ensureOutputCapacity(size_t total_max_points, size_t point_step) {
  size_t required_bytes = total_max_points * point_step;
  if (required_bytes == 0) return true;  // Nothing to allocate
  if (required_bytes <= output_capacity_ && d_accumulated_buffer_) return true;

  if (d_accumulated_buffer_) cudaFree(d_accumulated_buffer_);

  size_t new_cap = required_bytes + required_bytes / 2;
  CUDA_CHECK(cudaMalloc(&d_accumulated_buffer_, new_cap));

  output_capacity_ = new_cap;
  return true;
}

bool CudaTransformContext::ensurePackingCapacity() {
  size_t raw_bytes = 0;
  size_t copy_bytes = 0;
  size_t conversion_bytes = 0;
  size_t template_bytes = 0;
  for (const auto& input : pending_inputs_) {
    if (!input.needs_packing) continue;
    raw_bytes = std::max(raw_bytes, input.size_bytes);
    copy_bytes = std::max(copy_bytes, input.packing.copies.size() * sizeof(CudaFieldCopy));
    conversion_bytes = std::max(conversion_bytes, input.packing.conversions.size() * sizeof(CudaFieldConversion));
    template_bytes = std::max(template_bytes, input.packing.point_template.size());
  }
  const auto grow = [](void*& pointer, size_t& capacity, size_t required) {
    if (required <= capacity) return true;
    if (pointer) CUDA_CHECK(cudaFree(pointer));
    pointer = nullptr;
    capacity = 0;
    const size_t next_capacity = required + required / 2;
    CUDA_CHECK(cudaMalloc(&pointer, next_capacity));
    capacity = next_capacity;
    return true;
  };
  return grow(d_raw_input_, raw_input_capacity_, raw_bytes) && grow(d_packing_copies_, packing_copies_capacity_, copy_bytes) &&
         grow(d_packing_conversions_, packing_conversions_capacity_, conversion_bytes) &&
         grow(d_point_template_, point_template_capacity_, template_bytes);
}

bool CudaTransformContext::resetBatch(size_t total_max_points,
                                      size_t max_single_cloud_points,
                                      size_t input_point_step,
                                      size_t output_point_step,
                                      int src_x_offset,
                                      int src_y_offset,
                                      int src_z_offset,
                                      int dst_x_offset,
                                      int dst_y_offset,
                                      int dst_z_offset,
                                      int dst_time_offset,
                                      const std::vector<CudaFieldCopy>& copy_plan,
                                      float x_min,
                                      float x_max,
                                      float y_min,
                                      float y_max,
                                      float z_min,
                                      float z_max,
                                      bool range_enable) {
  if (current_input_point_step_ != 0 && current_input_point_step_ != input_point_step) {
    if (d_input_points_) cudaFree(d_input_points_);
    d_input_points_ = nullptr;
    input_capacity_ = 0;
  }
  current_input_point_step_ = input_point_step;
  current_output_point_step_ = output_point_step;
  current_src_x_offset_ = src_x_offset;
  current_src_y_offset_ = src_y_offset;
  current_src_z_offset_ = src_z_offset;
  current_dst_x_offset_ = dst_x_offset;
  current_dst_y_offset_ = dst_y_offset;
  current_dst_z_offset_ = dst_z_offset;
  current_dst_time_offset_ = dst_time_offset;
  current_x_min_ = x_min;
  current_x_max_ = x_max;
  current_y_min_ = y_min;
  current_y_max_ = y_max;
  current_z_min_ = z_min;
  current_z_max_ = z_max;
  current_range_enable_ = range_enable;

  // Treat max_single_cloud_points as the per-cloud slot size (padding)
  slot_size_points_ = max_single_cloud_points;
  if (slot_size_points_ == 0) slot_size_points_ = 1;
  num_slots_ = (slot_size_points_ > 0) ? (total_max_points / slot_size_points_) : 0;

  inputs_uploaded_ = false;
  pending_inputs_.clear();
  host_metadata_.clear();

  // Reset global counter
  CUDA_CHECK(cudaMemsetAsync(d_global_count_, 0, sizeof(unsigned int), static_cast<cudaStream_t>(stream_)));

  // Ensure capacity for output buffer
  if (!ensureOutputCapacity(total_max_points, output_point_step)) return false;

  // Ensure capacity for input buffer
  if (!ensureInputCapacity(total_max_points)) return false;

  // Ensure metadata capacity
  if (num_slots_ > metadata_capacity_) {
    if (d_cloud_metadata_) cudaFree(d_cloud_metadata_);
    if (h_cloud_metadata_pinned_) cudaFreeHost(h_cloud_metadata_pinned_);

    size_t new_cap = num_slots_ + 8;  // small buffer
    CUDA_CHECK(cudaMalloc(&d_cloud_metadata_, new_cap * sizeof(CloudMetadata)));
    CUDA_CHECK(cudaMallocHost(&h_cloud_metadata_pinned_, new_cap * sizeof(CloudMetadata)));
    metadata_capacity_ = new_cap;
  }

  // Upload copy plan
  num_copy_ops_ = static_cast<int>(copy_plan.size());
  if (num_copy_ops_ > 0) {
    size_t plan_bytes = num_copy_ops_ * sizeof(CudaFieldCopy);
    if (plan_bytes > copy_plan_capacity_) {
      if (d_copy_plan_) cudaFree(d_copy_plan_);
      CUDA_CHECK(cudaMalloc(&d_copy_plan_, plan_bytes));
      copy_plan_capacity_ = plan_bytes;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_copy_plan_, copy_plan.data(), plan_bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)));
  }

  return true;
}

bool CudaTransformContext::addCloud(const uint8_t* input_data,
                                    size_t num_points,
                                    const float* rotation_matrix_host,
                                    const float* translation_host,
                                    bool apply_transform,
                                    size_t slot_index,
                                    int desired_points,
                                    bool motion_compensation,
                                    int time_offset,
                                    unsigned int max_time_offset,
                                    int64_t time_rebase_units,
                                    const float* start_translation,
                                    const float* end_translation,
                                    const float* start_quaternion,
                                    const float* end_quaternion,
                                    int calibration_source_offset,
                                    int calibration_destination_offset,
                                    int calibration_source_datatype,
                                    int calibration_destination_datatype,
                                    int calibration_knot_count,
                                    const float* calibration_source,
                                    const float* calibration_target,
                                    const ObjectMotion& object_motion,
                                    const CudaPackingPlan* packing_plan) {
  if (num_points == 0) return true;

  if (inputs_uploaded_) {
    const auto found = std::find_if(pending_inputs_.begin(), pending_inputs_.end(), [&](const auto& input) {
      return input.slot_index == slot_index && input.data == input_data &&
             input.size_bytes == num_points * (packing_plan ? packing_plan->input_point_step : current_input_point_step_);
    });
    if (found == pending_inputs_.end()) return false;
  }
  // Compute strided sampling parameters for uniform spatial distribution
  const int total_points = static_cast<int>(num_points);
  int num_samples;
  float stride;

  if (desired_points > 0 && desired_points < total_points) {
    // Downsampling: use strided sampling
    num_samples = desired_points;
    stride = static_cast<float>(total_points) / static_cast<float>(desired_points);
  } else {
    // No downsampling: take all points
    num_samples = total_points;
    stride = 1.0f;
  }

  // Store metadata
  CloudMetadata meta;
  meta.num_points = total_points;
  meta.num_samples = num_samples;
  meta.stride = stride;
  meta.apply_transform = apply_transform ? 1 : 0;
  meta.motion_compensation = motion_compensation ? 1 : 0;
  meta.time_offset = time_offset;
  meta.max_time_offset = max_time_offset;
  meta.time_rebase_units = time_rebase_units;
  meta.object_motion = object_motion;
  meta.calibration_source_offset = calibration_source_offset;
  meta.calibration_destination_offset = calibration_destination_offset;
  meta.calibration_source_datatype = calibration_source_datatype;
  meta.calibration_destination_datatype = calibration_destination_datatype;
  meta.calibration_knot_count = min(calibration_knot_count, kMaxCalibrationKnots);
  if (meta.calibration_knot_count >= 2 && calibration_source && calibration_target) {
    memcpy(meta.calibration_source, calibration_source, meta.calibration_knot_count * sizeof(float));
    memcpy(meta.calibration_target, calibration_target, meta.calibration_knot_count * sizeof(float));
  } else {
    meta.calibration_knot_count = 0;
  }

  if (apply_transform) {
    memcpy(meta.rotation, rotation_matrix_host, 9 * sizeof(float));
    memcpy(meta.translation, translation_host, 3 * sizeof(float));
  } else {
    memset(meta.rotation, 0, 9 * sizeof(float));
    memset(meta.translation, 0, 3 * sizeof(float));
  }

  if (motion_compensation) {
    if (!start_translation || !end_translation || !start_quaternion || !end_quaternion) {
      return false;
    }
    memcpy(meta.start_translation, start_translation, 3 * sizeof(float));
    memcpy(meta.end_translation, end_translation, 3 * sizeof(float));
    memcpy(meta.start_quaternion, start_quaternion, 4 * sizeof(float));
    memcpy(meta.end_quaternion, end_quaternion, 4 * sizeof(float));
  } else {
    memset(meta.start_translation, 0, 3 * sizeof(float));
    memset(meta.end_translation, 0, 3 * sizeof(float));
    memset(meta.start_quaternion, 0, 4 * sizeof(float));
    memset(meta.end_quaternion, 0, 4 * sizeof(float));
    meta.start_quaternion[3] = 1.0F;
    meta.end_quaternion[3] = 1.0F;
  }

  if (host_metadata_.size() <= slot_index) {
    host_metadata_.resize(slot_index + 1);
  }
  host_metadata_[slot_index] = meta;

  if (!inputs_uploaded_) {
    // Queue input for upload
    InputCloudInfo info;
    info.data = input_data;
    info.size_bytes = num_points * (packing_plan ? packing_plan->input_point_step : current_input_point_step_);
    info.slot_index = slot_index;
    info.needs_packing = packing_plan != nullptr;
    if (packing_plan) info.packing = *packing_plan;
    pending_inputs_.push_back(info);
  }

  return true;
}

bool CudaTransformContext::uploadInputs(std::vector<uint32_t>* maximum_times) {
  auto stream = static_cast<cudaStream_t>(stream_);
  if (!ensurePackingCapacity()) return false;
  // 1. Upload all pending inputs to their slots
  for (const auto& info : pending_inputs_) {
    size_t dest_offset_bytes = info.slot_index * slot_size_points_ * current_input_point_step_;

    if (!info.needs_packing) {
      CUDA_CHECK(
          cudaMemcpyAsync(d_input_points_ + dest_offset_bytes, info.data, info.size_bytes, cudaMemcpyHostToDevice, stream));
      continue;
    }
    const auto& plan = info.packing;
    CUDA_CHECK(cudaMemcpyAsync(d_raw_input_, info.data, info.size_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_point_template_, plan.point_template.data(), plan.point_template.size(), cudaMemcpyHostToDevice,
                               stream));
    if (!plan.copies.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(d_packing_copies_, plan.copies.data(), plan.copies.size() * sizeof(CudaFieldCopy),
                                 cudaMemcpyHostToDevice, stream));
    }
    if (!plan.conversions.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(d_packing_conversions_, plan.conversions.data(),
                                 plan.conversions.size() * sizeof(CudaFieldConversion), cudaMemcpyHostToDevice, stream));
    }
    const size_t count = info.size_bytes / plan.input_point_step;
    packPointCloudKernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(d_raw_input_), d_input_points_ + dest_offset_bytes, count, plan.input_point_step,
        current_input_point_step_, static_cast<const uint8_t*>(d_point_template_),
        static_cast<const CudaFieldCopy*>(d_packing_copies_), static_cast<int>(plan.copies.size()),
        static_cast<const CudaFieldConversion*>(d_packing_conversions_), static_cast<int>(plan.conversions.size()));
    CUDA_CHECK(cudaGetLastError());
  }

  if (maximum_times && num_slots_ > 0) {
    if (num_slots_ > maximum_times_capacity_) {
      if (d_maximum_times_) CUDA_CHECK(cudaFree(d_maximum_times_));
      if (h_maximum_times_pinned_) CUDA_CHECK(cudaFreeHost(h_maximum_times_pinned_));
      d_maximum_times_ = h_maximum_times_pinned_ = nullptr;
      maximum_times_capacity_ = 0;
      CUDA_CHECK(cudaMalloc(&d_maximum_times_, num_slots_ * sizeof(uint32_t)));
      CUDA_CHECK(cudaMallocHost(&h_maximum_times_pinned_, num_slots_ * sizeof(uint32_t)));
      maximum_times_capacity_ = num_slots_;
    }
    CUDA_CHECK(cudaMemsetAsync(d_maximum_times_, 0, num_slots_ * sizeof(uint32_t), stream));
    for (const auto& input : pending_inputs_) {
      if (input.time_offset < 0) continue;
      const size_t count = input.size_bytes / (input.needs_packing ? input.packing.input_point_step : current_input_point_step_);
      if (!count) continue;
      maximumPointTimeKernel<<<(count + 255) / 256, 256, 0, stream>>>(
          d_input_points_ + input.slot_index * slot_size_points_ * current_input_point_step_, count, current_input_point_step_,
          input.time_offset, static_cast<unsigned int*>(d_maximum_times_) + input.slot_index);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemcpyAsync(h_maximum_times_pinned_, d_maximum_times_, num_slots_ * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto* values = static_cast<const uint32_t*>(h_maximum_times_pinned_);
    maximum_times->assign(values, values + num_slots_);
  }
  if (maximum_times && num_slots_ == 0) maximum_times->clear();
  inputs_uploaded_ = true;
  return true;
}

bool CudaTransformContext::prepareInputs(const std::vector<CudaInputCloud>& inputs, std::vector<uint32_t>& maximum_times) {
  if (inputs_uploaded_ || !pending_inputs_.empty() || !host_metadata_.empty()) return false;
  std::vector<InputCloudInfo> staged;
  staged.reserve(inputs.size());
  for (const auto& input : inputs) {
    if (!input.num_points) continue;
    if (!input.data || input.slot_index >= num_slots_ || input.num_points > slot_size_points_) return false;
    if (input.time_offset >= 0 && static_cast<size_t>(input.time_offset) + sizeof(uint32_t) > current_input_point_step_)
      return false;
    if (std::any_of(staged.begin(), staged.end(), [&](const auto& value) { return value.slot_index == input.slot_index; }))
      return false;
    const size_t stride = input.packing_plan ? input.packing_plan->input_point_step : current_input_point_step_;
    if (stride == 0) return false;
    InputCloudInfo info;
    info.data = input.data;
    info.size_bytes = input.num_points * stride;
    info.slot_index = input.slot_index;
    info.needs_packing = input.packing_plan != nullptr;
    if (input.packing_plan) info.packing = *input.packing_plan;
    info.time_offset = input.time_offset;
    staged.push_back(std::move(info));
  }
  pending_inputs_ = std::move(staged);
  return uploadInputs(&maximum_times);
}

bool CudaTransformContext::getBatchOutput(std::vector<uint8_t>& output_data, size_t& valid_count) {
  if (host_metadata_.empty()) {
    valid_count = 0;
    return true;
  }

  cudaStream_t stream = static_cast<cudaStream_t>(stream_);

  if (!inputs_uploaded_ && !uploadInputs(nullptr)) return false;
  // 2. Upload metadata
  size_t meta_count = host_metadata_.size();
  CloudMetadata* pinned_meta = static_cast<CloudMetadata*>(h_cloud_metadata_pinned_);
  memcpy(pinned_meta, host_metadata_.data(), meta_count * sizeof(CloudMetadata));

  CUDA_CHECK(cudaMemcpyAsync(d_cloud_metadata_, pinned_meta, meta_count * sizeof(CloudMetadata), cudaMemcpyHostToDevice, stream));

  // Trailing staged inputs without accepted transform metadata must not reuse
  // device metadata from an earlier batch.
  // 3. Launch Fused Kernel
  int threads_per_block = 256;
  int total_slot_points = static_cast<int>(num_slots_ * slot_size_points_);
  int num_blocks = (total_slot_points + threads_per_block - 1) / threads_per_block;

  fusedTransformKernel<<<num_blocks, threads_per_block, 0, stream>>>(
      d_input_points_, d_accumulated_buffer_, d_global_count_, static_cast<CloudMetadata*>(d_cloud_metadata_),
      static_cast<CudaFieldCopy*>(d_copy_plan_), num_copy_ops_, static_cast<int>(meta_count), static_cast<int>(slot_size_points_),
      static_cast<int>(current_input_point_step_), static_cast<int>(current_output_point_step_), current_src_x_offset_,
      current_src_y_offset_, current_src_z_offset_, current_dst_x_offset_, current_dst_y_offset_, current_dst_z_offset_,
      current_dst_time_offset_, current_x_min_, current_x_max_, current_y_min_, current_y_max_, current_z_min_, current_z_max_,
      current_range_enable_ ? 1 : 0);

  CUDA_CHECK(cudaGetLastError());

  // 4. Read back count (Async)
  CUDA_CHECK(cudaMemcpyAsync(h_global_count_pinned_, d_global_count_, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));

  // 5. Synchronize to get the count
  CUDA_CHECK(cudaStreamSynchronize(stream));

  unsigned int total_valid = *h_global_count_pinned_;
  valid_count = static_cast<size_t>(total_valid);

  if (valid_count == 0) {
    output_data.clear();
    return true;
  }

  // 6. Resize output vector and read back data
  output_data.resize(valid_count * current_output_point_step_);

  // Direct copy to std::vector (driver will handle staging)
  CUDA_CHECK(
      cudaMemcpy(output_data.data(), d_accumulated_buffer_, valid_count * current_output_point_step_, cudaMemcpyDeviceToHost));

  return true;
}

}  // namespace cuda
}  // namespace point_cloud_fusion
