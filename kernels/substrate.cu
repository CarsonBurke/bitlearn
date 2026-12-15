#include <math.h>
#include <stddef.h>
#include <stdint.h>

// ABI mirrored by src/substrate/cuda.rs. All wire addresses fit uint32_t;
// population offsets and packed-program strides use 64-bit arithmetic.
struct KernelConfig {
    uint64_t program_stride, arena_stride;
    uint64_t neutral_prefix_bits, score_start_bit, score_end_bit, total_bits;
    uint32_t gates, state_bits, prediction_bits, input_count;
};
static_assert(sizeof(KernelConfig) == 64, "substrate config ABI");
static_assert(offsetof(KernelConfig, gates) == 48, "substrate gates ABI");

__device__ __forceinline__ void feedback(uint8_t* ports, uint32_t prediction,
        bool outcome, bool valid, uint32_t bits) {
    ports[0] = 0;
    ports[1] = 1;
    ports[2] = valid;
    ports[3] = valid && outcome;
    for (uint32_t i = 0; i < bits; ++i)
        ports[4 + i] = valid ? ((prediction >> i) & 1u) : 0;
    // Up to 33 signed bits: use a 64-bit numerator, and convert to unsigned
    // before shifting to specify the two's-complement representation exactly.
    const int64_t residual = (outcome ? (int64_t(1) << (bits + 1)) : 0)
        - (2 * int64_t(prediction) + 1);
    for (uint32_t i = 0; i < bits + 2; ++i)
        ports[4 + bits + i] = valid ? ((uint64_t(residual) >> i) & 1u) : 0;
}

// One block owns an entire fresh life. Both storage modes use the identical
// level schedule and barriers; no per-bit launches, host synchronization, or
// global cross-block dependencies are needed.
template <bool SHARED>
__device__ void execute(const uint32_t* programs, uint32_t* states,
        uint8_t* global_arena, uint8_t* shared_arena, const uint8_t* inputs,
        const uint8_t* targets, double* losses, const KernelConfig& c,
        uint32_t transition, uint32_t capture) {
    __shared__ uint32_t prediction;
    __shared__ uint32_t next_prediction;
    const uint64_t world = blockIdx.x;
    const uint32_t* program = programs + world * c.program_stride;
    const uint32_t* tables = program + uint64_t(3) * c.gates;
    const uint32_t* birth = tables + c.gates;
    const uint32_t* next_state = birth + c.state_bits;
    const uint32_t* outputs = next_state + c.state_bits;
    const uint32_t* order = outputs + c.prediction_bits + 1;
    const uint32_t* offsets = order + c.gates;
    const uint32_t levels = offsets[c.gates + 1];
    uint32_t* saved = states + world * (uint64_t(c.state_bits) + 1);
    uint8_t* wires = SHARED ? shared_arena : global_arena + world * c.arena_stride;
    uint8_t* next = wires + uint64_t(c.input_count) + c.gates;
    for (uint64_t i = threadIdx.x; i < c.state_bits; i += blockDim.x)
        wires[i] = transition ? saved[i] : birth[i];
    if (threadIdx.x == 0)
        prediction = transition ? saved[c.state_bits] : outputs[c.prediction_bits];
    __syncthreads();
    double loss = 0.0;
    for (uint64_t bit = 0; bit < c.total_bits; ++bit) {
        if (threadIdx.x == 0) {
            // Targets occur only in this observation, never in feedback or wires.
            if (!transition && bit >= c.score_start_bit && bit < c.score_end_bit) {
                const double p = (double(prediction) + 0.5) / double(uint64_t(1) << c.prediction_bits);
                const bool target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
                loss -= log2(target ? p : 1.0 - p);
            }
            const bool valid = transition ? targets[world] != 0 : bit >= c.neutral_prefix_bits;
            const bool outcome = transition ? inputs[world] != 0
                : ((inputs[bit / 8] >> (7 - bit % 8)) & 1);
            feedback(wires + c.state_bits, prediction, outcome, valid, c.prediction_bits);
        }
        __syncthreads();
        for (uint32_t level = 0; level < levels; ++level) {
            for (uint64_t position = uint64_t(offsets[level]) + threadIdx.x;
                    position < offsets[level + 1]; position += blockDim.x) {
                const uint32_t gate = order[position];
                const uint32_t* sources = program + uint64_t(3) * gate;
                const uint32_t index = wires[sources[0]] | (wires[sources[1]] << 1)
                    | (wires[sources[2]] << 2);
                wires[uint64_t(c.input_count) + gate] = (tables[gate] >> index) & 1;
            }
            __syncthreads();
        }
        for (uint64_t i = threadIdx.x; i < c.state_bits; i += blockDim.x)
            next[i] = wires[next_state[i]];
        if (threadIdx.x == 0) {
            uint32_t code = 0;
            for (uint32_t i = 0; i < c.prediction_bits; ++i)
                code |= uint32_t(wires[outputs[i]]) << i;
            next_prediction = code;
        }
        // Every next-memory and output read completes before ANY old memory is
        // overwritten, including direct output routes from old memory.
        __syncthreads();
        for (uint64_t i = threadIdx.x; i < c.state_bits; i += blockDim.x)
            wires[i] = next[i];
        if (threadIdx.x == 0) prediction = next_prediction;
        __syncthreads();
    }
    if (!transition && threadIdx.x == 0) losses[world] = loss;
    if (capture || transition) {
        for (uint64_t i = threadIdx.x; i < c.state_bits; i += blockDim.x)
            saved[i] = wires[i];
        if (threadIdx.x == 0) saved[c.state_bits] = prediction;
    }
}

extern "C" __global__ void substrate_shared(const uint32_t* programs,
        uint32_t* states, uint8_t* arena, const uint8_t* inputs,
        const uint8_t* targets, double* losses, KernelConfig c,
        uint32_t transition, uint32_t capture) {
    extern __shared__ uint8_t storage[];
    execute<true>(programs, states, arena, storage, inputs, targets, losses, c, transition, capture);
}

extern "C" __global__ void substrate_global(const uint32_t* programs,
        uint32_t* states, uint8_t* arena, const uint8_t* inputs,
        const uint8_t* targets, double* losses, KernelConfig c,
        uint32_t transition, uint32_t capture) {
    execute<false>(programs, states, arena, nullptr, inputs, targets, losses, c, transition, capture);
}
