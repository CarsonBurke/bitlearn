#include <math.h>
#include <stddef.h>
#include <stdint.h>

// ABI mirrored by KernelConfig in src/substrate/cuda.rs. Axis zero is fastest.
struct KernelConfig {
    uint64_t dims[4], strides[4];
    uint64_t volume, worlds;
    uint64_t input, output_start, output_count;
    uint64_t neutral_prefix_bits, score_start_bit, score_end_bit;
    uint64_t total_bits;
    uint32_t steps_per_bit, dimensions, channels, reserved;
};
static_assert(sizeof(KernelConfig) == 152, "substrate host/device config ABI");
static_assert(offsetof(KernelConfig, total_bits) == 128, "substrate total_bits ABI");
static_assert(offsetof(KernelConfig, steps_per_bit) == 136, "substrate steps ABI");
static_assert(offsetof(KernelConfig, channels) == 144, "substrate channels ABI");

__device__ __forceinline__ uint64_t collide(uint64_t mask) {
    if (mask == 0 || (mask & 1)) return mask;
    // The least occupied channel identifies the plane. Exact whole-mask matches
    // make any extra particle, including one in another plane, pass through.
    const uint32_t base = 1 + ((uint32_t(__ffsll((long long)mask)) - 2) & ~7u);
    uint64_t replacement;
    switch (mask >> base) {
        case 0x03: replacement = 0x10; break;
        case 0x10: replacement = 0x03; break;
        case 0x0c: replacement = 0x20; break;
        case 0x20: replacement = 0x0c; break;
        case 0x05: replacement = 0x40; break;
        case 0x40: replacement = 0x05; break;
        case 0x0a: replacement = 0x80; break;
        case 0x80: replacement = 0x0a; break;
        default: return mask;
    }
    return replacement << base;
}

__device__ __forceinline__ uint64_t stream_collide(const uint64_t* state,
        uint64_t site, const KernelConfig& c, bool reveal = false, bool input = false) {
    int64_t lo[4], hi[4];
    uint64_t remainder = site;
    #pragma unroll
    for (uint32_t axis = 0; axis < 4; ++axis) {
        if (axis < c.dimensions) {
            const uint64_t radix = c.dims[axis];
            uint64_t coordinate;
            if ((radix & (radix - 1)) == 0) {
                coordinate = remainder & (radix - 1);
                remainder >>= __ffsll((long long)radix) - 1;
            } else {
                coordinate = remainder % radix;
                remainder /= radix;
            }
            const int64_t stride = (int64_t)c.strides[axis];
            const int64_t wrap = (int64_t)(radix - 1) * stride;
            lo[axis] = coordinate == 0 ? wrap : -stride;
            hi[axis] = coordinate + 1 == radix ? -wrap : stride;
        }
    }
    const int64_t i = (int64_t)site;
    uint64_t mask = state[site] & 1;
    uint32_t base = 1;
    #pragma unroll
    for (uint32_t a = 0; a < 3; ++a) {
        #pragma unroll
        for (uint32_t b = a + 1; b < 4; ++b) {
            if (b < c.dimensions) {
                const uint64_t source = uint64_t(i + lo[a] + lo[b]);
                // A read-only overlay on channel 1 implements the causal reveal
                // without mutating a source while another thread still reads it.
                const uint64_t first = reveal && base == 1 && source == c.input
                    ? (input ? 2 : 0) : state[source];
                mask |= first & (uint64_t(1) << base);
                mask |= state[i + lo[a] + hi[b]] & (uint64_t(1) << (base + 1));
                mask |= state[i + hi[a] + lo[b]] & (uint64_t(1) << (base + 2));
                mask |= state[i + hi[a] + hi[b]] & (uint64_t(1) << (base + 3));
                mask |= state[i + lo[a]] & (uint64_t(1) << (base + 4));
                mask |= state[i + hi[a]] & (uint64_t(1) << (base + 5));
                mask |= state[i + lo[b]] & (uint64_t(1) << (base + 6));
                mask |= state[i + hi[b]] & (uint64_t(1) << (base + 7));
                base += 8;
            }
        }
    }
    return collide(mask);
}

__device__ __forceinline__ void advance_shared(uint64_t*& state, uint64_t*& next,
        uint64_t steps, const KernelConfig& c, bool reveal = false, bool input = false) {
    for (uint64_t step = 0; step < steps; ++step) {
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x)
            next[i] = stream_collide(state, i, c, reveal && step == 0, input);
        // Sources stay immutable for the whole step; destinations are independent.
        __syncthreads();
        uint64_t* previous = state;
        state = next;
        next = previous;
    }
}

__device__ __forceinline__ double observed_loss(const uint64_t* state,
        const uint8_t* targets, uint64_t bit, const KernelConfig& c) {
    // Count exactly before the single f64 division, matching the CPU oracle.
    // Targets are read here and nowhere in the physical state transitions.
    uint64_t occupied = 0;
    for (uint64_t i = 0; i < c.output_count; ++i)
        occupied += __popcll(state[c.output_start + i] >> 1);
    const double mean = double(occupied) / (double(c.output_count) * double(c.channels - 1));
    constexpr double eps = 1.0 / 65536.0;
    const double p = eps + (1.0 - 2.0 * eps) * mean;
    const uint32_t target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
    return -log2(target ? p : 1.0 - p);
}

__device__ __forceinline__ bool revealed_input(const uint8_t* inputs,
        uint64_t bit, const KernelConfig& c) {
    return bit >= c.neutral_prefix_bits && ((inputs[bit / 8] >> (7 - bit % 8)) & 1);
}

// Small worlds use exactly two N-word fields in shared memory.
extern "C" __global__ void substrate_advance_shared(uint64_t* states, KernelConfig c,
        uint64_t steps) {
    extern __shared__ uint64_t storage[];
    for (uint64_t world = blockIdx.x; world < c.worlds; world += gridDim.x) {
        uint64_t* state = storage;
        uint64_t* next = storage + c.volume;
        uint64_t* global = states + world * c.volume;
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) state[i] = global[i];
        __syncthreads();
        advance_shared(state, next, steps, c);
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) global[i] = state[i];
        __syncthreads();
    }
}

// One fused, causal raw-bit life per world, with no target-dependent dynamics.
extern "C" __global__ void substrate_score_shared(uint64_t* states,
        const uint8_t* inputs, const uint8_t* targets, double* losses,
        KernelConfig c, uint32_t capture) {
    extern __shared__ uint64_t storage[];
    for (uint64_t world = blockIdx.x; world < c.worlds; world += gridDim.x) {
        uint64_t* state = storage;
        uint64_t* next = storage + c.volume;
        uint64_t* global = states + world * c.volume;
        for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) state[i] = global[i];
        __syncthreads();
        double loss = 0.0;
        for (uint64_t bit = 0; bit < c.total_bits; ++bit) {
            if (threadIdx.x == 0 && bit >= c.score_start_bit && bit < c.score_end_bit)
                loss += observed_loss(state, targets, bit, c);
            // Prediction reads the old field while streaming reads its revealed
            // overlay. The step barrier also completes prediction before reuse.
            advance_shared(state, next, c.steps_per_bit, c, true, revealed_input(inputs, bit, c));
        }
        if (threadIdx.x == 0) losses[world] = loss;
        if (capture) {
            for (uint64_t i = threadIdx.x; i < c.volume; i += blockDim.x) global[i] = state[i];
        }
        __syncthreads();
    }
}

// One launch per synchronous step, with cached global ping-pong buffers.
extern "C" __global__ void substrate_advance_global(const uint64_t* states,
        uint64_t* next, KernelConfig c) {
    const uint64_t count = c.volume * c.worlds;
    const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += step) {
        const uint64_t site = (c.volume & (c.volume - 1)) == 0
            ? index & (c.volume - 1) : index % c.volume;
        next[index] = stream_collide(states + (index - site), site, c);
    }
}

// One thread owns each world's observation and channel-1 reveal before streaming.
extern "C" __global__ void substrate_observe_reveal(uint64_t* states,
        const uint8_t* inputs, const uint8_t* targets, double* losses,
        KernelConfig c, uint64_t bit) {
    const uint64_t step = uint64_t(blockDim.x) * gridDim.x;
    for (uint64_t world = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         world < c.worlds; world += step) {
        uint64_t* state = states + world * c.volume;
        double loss = bit == 0 ? 0.0 : losses[world];
        if (bit >= c.score_start_bit && bit < c.score_end_bit)
            loss += observed_loss(state, targets, bit, c);
        losses[world] = loss;
        state[c.input] = (state[c.input] & ~uint64_t(2)) | (revealed_input(inputs, bit, c) ? 2 : 0);
    }
}
