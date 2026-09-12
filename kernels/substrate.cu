#include <math.h>
#include <stdint.h>

// ABI mirrored by KernelConfig in src/substrate/cuda.rs. Axis zero is fastest.
struct KernelConfig {
    uint64_t dims[4], strides[4];
    uint64_t volume, worlds;
    uint64_t input, output_start, output_count;
    uint64_t neutral_prefix_bits, score_start_bit, score_end_bit;
    uint64_t total_bits, phases_per_bit;
    uint32_t dimensions, phase_count, schedule[12];
};
static_assert(sizeof(KernelConfig) == 200, "substrate host/device config ABI");

__device__ __forceinline__ float restore(float x) {
    if (x <= 0.5f) return (x * x) * (3.0f - 2.0f * x);
    const float y = 1.0f - x;
    return 1.0f - (y * y) * (3.0f - 2.0f * y);
}

// P(h(h(x))) uses explicitly nested interpolation in the reference's f32 order.
// Build with --fmad=false: fusion changes this physical trajectory.
__device__ __forceinline__ void update_block(float* state, uint64_t block,
                                             uint32_t phase, const KernelConfig& c) {
    const uint32_t a = phase & 3u, b = (phase >> 2) & 3u;
    const uint32_t parity = phase >> 4;
    uint64_t origin = 0;
    int64_t da = 0, db = 0;
    #pragma unroll
    for (uint32_t axis = 0; axis < 4; ++axis) {
        if (axis < c.dimensions) {
            const bool paired = axis == a || axis == b;
            const uint64_t radix = paired ? c.dims[axis] / 2 : c.dims[axis];
            uint64_t coordinate;
            // Validated shapes have nonzero radices, including radix one.
            if ((radix & (radix - 1)) == 0) {
                coordinate = block & (radix - 1);
                block >>= __ffsll(static_cast<long long>(radix)) - 1;
            } else {
                coordinate = block % radix;
                block /= radix;
            }
            if (paired) coordinate = 2 * coordinate + parity;
            origin += coordinate * c.strides[axis];
            const int64_t delta = coordinate + 1 == c.dims[axis]
                ? -int64_t((c.dims[axis] - 1) * c.strides[axis])
                : int64_t(c.strides[axis]);
            if (axis == a) da = delta;
            if (axis == b) db = delta;
        }
    }
    const uint64_t indices[4] = {origin, uint64_t(int64_t(origin) + da),
        uint64_t(int64_t(origin) + db), uint64_t(int64_t(origin) + da + db)};
    float x[4];
    bool binary = true;
    uint32_t word = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = state[indices[i]];
        binary &= x[i] == 0.0f || x[i] == 1.0f;
        word |= uint32_t(x[i] == 1.0f) << i;
    }
    if (binary) {
        // h fixes 0 and 1 exactly. Nibble i is BBM[i], lowest nibble first.
        const uint32_t output = (0xfedcba6179523480ull >> (4 * word)) & 15u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) state[indices[i]] = float((output >> i) & 1u);
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = restore(restore(x[i]));
    const uint8_t table[16] = {0, 8, 4, 3, 2, 5, 9, 7, 1, 6, 10, 11, 12, 13, 14, 15};
    #pragma unroll
    for (int out = 0; out < 4; ++out) {
        float values[16];
        #pragma unroll
        for (int word = 0; word < 16; ++word)
            values[word] = float((table[word] >> out) & 1);
        #pragma unroll
        for (int axis = 0; axis < 4; ++axis) {
            #pragma unroll
            for (int row = 0; row < (8 >> axis); ++row) {
                const float low = values[2 * row], high = values[2 * row + 1];
                values[row] = low + (high - low) * x[axis];
            }
        }
        state[indices[out]] = values[0];
    }
}

__device__ __forceinline__ double observed_loss(const float* state,
        const uint8_t* targets, uint64_t bit, const KernelConfig& c) {
    // Serial f64 accumulation intentionally matches the oracle, including for
    // user-selected output regions. Targets are read here and nowhere in physics.
    double total = 0.0;
    for (uint64_t i = 0; i < c.output_count; ++i)
        total += double(state[c.output_start + i]);
    constexpr double eps = 1.0 / 65536.0;
    const double p = eps + (1.0 - 2.0 * eps) * total / double(c.output_count);
    const uint32_t target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
    return -log2(target ? p : 1.0 - p);
}

__device__ __forceinline__ float revealed_input(const uint8_t* inputs,
        uint64_t bit, const KernelConfig& c) {
    return bit < c.neutral_prefix_bits ? 0.5f
        : float((inputs[bit / 8] >> (7 - bit % 8)) & 1);
}

// Small worlds live entirely in shared memory for the whole requested advance.
extern "C" __global__ void substrate_advance_shared(float* states, KernelConfig c,
        uint64_t start_phase, uint64_t phases) {
    extern __shared__ float state[];
    for (uint64_t world = blockIdx.x; world < c.worlds; world += gridDim.x) {
        float* global = states + world * c.volume;
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) state[i] = global[i];
        __syncthreads();
        uint32_t slot = uint32_t(start_phase % c.phase_count);
        for (uint64_t step = 0; step < phases; ++step) {
            const uint32_t phase = c.schedule[slot];
            for (uint64_t block = threadIdx.x; block < c.volume / 4; block += blockDim.x)
                update_block(state, block, phase, c);
            __syncthreads();
            if (++slot == c.phase_count) slot = 0;
        }
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) global[i] = state[i];
        // Protect shared storage if a physical block executes another world.
        __syncthreads();
    }
}

// One fused, causal raw-bit life per world. A barrier completes each partition;
// no atomics, global intermediate states, or target-dependent state transitions.
extern "C" __global__ void substrate_score_shared(float* states,
        const uint8_t* inputs, const uint8_t* targets, double* losses,
        KernelConfig c, uint32_t capture) {
    extern __shared__ float state[];
    for (uint64_t world = blockIdx.x; world < c.worlds; world += gridDim.x) {
        float* global = states + world * c.volume;
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) state[i] = global[i];
        __syncthreads();
        double loss = 0.0;
        uint32_t slot = 0;
        for (uint64_t bit = 0; bit < c.total_bits; ++bit) {
            if (threadIdx.x == 0) {
                if (bit >= c.score_start_bit && bit < c.score_end_bit)
                    loss += observed_loss(state, targets, bit, c);
                // Prediction always precedes the corresponding input reveal.
                state[c.input] = revealed_input(inputs, bit, c);
            }
            __syncthreads();
            for (uint64_t step = 0; step < c.phases_per_bit; ++step) {
                const uint32_t phase = c.schedule[slot];
                for (uint64_t block = threadIdx.x; block < c.volume / 4; block += blockDim.x)
                    update_block(state, block, phase, c);
                __syncthreads();
                if (++slot == c.phase_count) slot = 0;
            }
        }
        if (threadIdx.x == 0) losses[world] = loss;
        if (capture) {
            for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) global[i] = state[i];
        }
        __syncthreads();
    }
}

// Large worlds use in-place disjoint partitions and a launch-order phase fence.
// Flattening world and block avoids CUDA's grid-y and per-world size limits.
extern "C" __global__ void substrate_phase_global(float* states, KernelConfig c,
                                                  uint32_t phase) {
    const uint64_t per_world = c.volume / 4;
    const uint64_t count = per_world * c.worlds;
    const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += step) {
        update_block(states + (index / per_world) * c.volume,
                     index % per_world, phase, c);
    }
}

// Separate launches provide the global causal barrier before the next phase.
extern "C" __global__ void substrate_observe_reveal(float* states,
        const uint8_t* inputs, const uint8_t* targets, double* losses,
        KernelConfig c, uint64_t bit) {
    const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
    for (uint64_t world = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         world < c.worlds; world += step) {
        float* state = states + world * c.volume;
        double loss = bit == 0 ? 0.0 : losses[world];
        if (bit >= c.score_start_bit && bit < c.score_end_bit)
            loss += observed_loss(state, targets, bit, c);
        losses[world] = loss;
        state[c.input] = revealed_input(inputs, bit, c);
    }
}
