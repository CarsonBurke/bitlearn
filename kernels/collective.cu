#include <math.h>
#include <stdint.h>
#include "graph_common.cuh"

// All row-major traces are raw production f32 p(1), not rounded/clipped logits.
extern "C" __global__ void collective_predict(
    const float* params, const int* sources, const int* lives,
    const uint8_t* bytes, float* traces, uint64_t n_bits
) {
    const int* life = lives + 6 * blockIdx.x;
    const int start = life[0], n = life[1], output = life[2];
    const uint64_t byte_start = life[3], byte_count = life[4];
    float* trace = traces + uint64_t(life[5]) * n_bits + byte_start * 8;
    bytes += byte_start;
    extern __shared__ float workspace[];
    float* state = workspace;
    float* next = workspace + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        state[i] = params[6 * (start + i) + 5];
    __syncthreads();
    float previous = 0.5f;
    for (uint64_t bit = 0; bit < byte_count * 8; ++bit) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int index = start + i;
            next[i] = graph_tick(params + 6 * index, sources[2 * index],
                sources[2 * index + 1], state, previous, i);
        }
        __syncthreads();
        // The target has not been revealed to any node at scoring time.
        if (threadIdx.x == 0) trace[bit] = graph_source(output, next, previous);
        __syncthreads();
        float* old = state;
        state = next;
        next = old;
        previous = float((bytes[bit >> 3] >> (7 - (bit & 7))) & 1);
    }
}

__device__ __forceinline__ double observed(float raw, const uint8_t* bytes, uint64_t bit, double eps) {
    // NaN/inf is an error, not an implicit fmin/fmax fallback probability.
    if (!isfinite(raw)) return NAN;
    const double p = fmin(1.0 - eps, fmax(eps, double(raw)));
    return ((bytes[bit >> 3] >> (7 - (bit & 7))) & 1) ? p : 1.0 - p;
}

extern "C" __global__ void collective_sum(
    const float* traces, const uint8_t* bytes, double* sums,
    uint64_t n_bits, int rows, double eps
) {
    for (uint64_t bit = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         bit < n_bits; bit += uint64_t(gridDim.x) * blockDim.x) {
        double sum = 0.0;
        for (int row = 0; row < rows; ++row)
            sum += observed(traces[uint64_t(row) * n_bits + bit], bytes, bit, eps);
        sums[bit] = sum;
    }
}

// Fixed deterministic reduction tree, avoiding floating-point atomics.
__device__ __forceinline__ void write_partial(double value, double* partials, uint64_t index) {
    __shared__ double work[256];
    work[threadIdx.x] = value;
    __syncthreads();
    for (int width = 128; width > 0; width >>= 1) {
        if (threadIdx.x < width) work[threadIdx.x] += work[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[index] = work[0];
}

// A block covers 1024 bits. Grid y is a comparison row; x a tile.
extern "C" __global__ void collective_gains(
    const float* residents, const double* sums, const float* candidates,
    const uint8_t* bytes, const int* comparisons, double* partials,
    uint64_t n_bits, double eps
) {
    const uint64_t row = blockIdx.y;
    const uint64_t candidate = uint64_t(comparisons[2 * row]) * n_bits;
    const uint64_t victim = uint64_t(comparisons[2 * row + 1]) * n_bits;
    const uint64_t begin = uint64_t(blockIdx.x) * 1024;
    double gain = 0.0;
    for (uint64_t bit = begin + threadIdx.x; bit < n_bits && bit < begin + 1024; bit += 256) {
        const double pc = observed(candidates[candidate + bit], bytes, bit, eps);
        const double pj = observed(residents[victim + bit], bytes, bit, eps);
        // sums = K*P, exactly the arithmetic mixture denominator. log1p
        // preserves evidence when pc and pj are nearly indistinguishable.
        gain += log1p((pc - pj) / sums[bit]) / 0.693147180559945309417232121458176568;
    }
    write_partial(gain, partials, row * gridDim.x + blockIdx.x);
}

extern "C" __global__ void collective_losses(
    const float* traces, const double* sums, const uint8_t* bytes,
    double* partials, uint64_t n_bits, int residents, int individual, double eps
) {
    const uint64_t row = blockIdx.y;
    const uint64_t begin = uint64_t(blockIdx.x) * 1024;
    double loss = 0.0;
    for (uint64_t bit = begin + threadIdx.x; bit < n_bits && bit < begin + 1024; bit += 256) {
        const double p = individual ? observed(traces[row * n_bits + bit], bytes, bit, eps)
                                    : sums[bit] / double(residents);
        loss -= log2(p);
    }
    write_partial(loss, partials, row * gridDim.x + blockIdx.x);
}

extern "C" __global__ void collective_reduce(
    const double* partials, double* results, uint64_t tiles, uint64_t n_bytes
) {
    double total = 0.0;
    for (uint64_t tile = threadIdx.x; tile < tiles; tile += 256)
        total += partials[uint64_t(blockIdx.x) * tiles + tile];
    write_partial(total / double(n_bytes), results, blockIdx.x);
}

extern "C" __global__ void collective_replace(
    float* residents, double* sums, const float* candidates, const uint8_t* bytes,
    uint64_t n_bits, int slot, int candidate, double eps
) {
    for (uint64_t bit = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         bit < n_bits; bit += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t resident_index = uint64_t(slot) * n_bits + bit;
        const float replacement = candidates[uint64_t(candidate) * n_bits + bit];
        sums[bit] += observed(replacement, bytes, bit, eps)
                   - observed(residents[resident_index], bytes, bit, eps);
        residents[resident_index] = replacement;
    }
}
