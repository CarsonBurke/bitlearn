#include <math.h>
#include <stdint.h>
#include "graph_common.cuh"

static constexpr int BYTE_VALUES = 256;

// The public kernels launch 256 threads. Transpose their values into eight
// strided warps so shuffle distances 16..1 reproduce the original block-tree
// distances 128..8, then reduce the eight warp results at distances 4..1.
// Unlike a contiguous-warp reduction, this preserves every f64 addition pair.
// A padded shared-memory row avoids bank conflicts on the transposed reads.
static constexpr int REDUCTION_VALUES = 32 * 9 + 8;

template <bool Maximum>
__device__ __forceinline__ double block_reduce(double value, double* work) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    double* partials = work + 32 * 9;
    work[(threadIdx.x >> 3) * 9 + (threadIdx.x & 7)] = value;
    __syncthreads();
    value = work[lane * 9 + warp];
    for (int width = 16; width > 0; width >>= 1) {
        const double other = __shfl_down_sync(0xffffffffu, value, width);
        if (lane < width) value = Maximum ? fmax(value, other) : value + other;
    }
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    value = lane < 8 ? partials[lane] : 0.0;
    for (int width = 4; width > 0; width >>= 1) {
        const double other = __shfl_down_sync(0xffffffffu, value, width);
        if (lane < width) value = Maximum ? fmax(value, other) : value + other;
    }
    // Every warp owns its result in registers. The next call's first barrier
    // protects partials from reuse, so no trailing scratch-consumption barrier.
    return __shfl_sync(0xffffffffu, value, 0);
}

// Source-only UTF-8 boundaries. A valid unfinished suffix remains withheld;
// malformed bytes are complete singleton units, including orphan continuations.
__device__ __forceinline__ int codepoint_bytes(
    const uint8_t* input, uint64_t remaining, bool* complete
) {
    const uint8_t a = input[0];
    const int n = a < 0x80 ? 1 : a >= 0xc2 && a <= 0xdf ? 2
        : a >= 0xe0 && a <= 0xef ? 3 : a >= 0xf0 && a <= 0xf4 ? 4 : 1;
    *complete = true;
    for (int j = 1; j < n && uint64_t(j) < remaining; ++j)
        if (input[j] < 0x80 || input[j] > 0xbf) return 1;
    if (remaining > 1) {
        if (n >= 3 && ((a == 0xe0 && input[1] < 0xa0) || (a == 0xed && input[1] >= 0xa0))) return 1;
        if (n == 4 && ((a == 0xf0 && input[1] < 0x90) || (a == 0xf4 && input[1] >= 0x90))) return 1;
    }
    if (uint64_t(n) > remaining) {
        *complete = false;
        return int(remaining);
    }
    return n;
}

// One block per fresh life. One shared readout predicts the next byte; neutral
// ticks advance within a character before any of its actual bytes are revealed.
extern "C" __global__ void collective_predict(
    const float* params, const int* sources, const int* lives,
    const float* logits, const int* logit_sources, const uint8_t* inputs,
    float* traces, float* authorities, uint64_t n_bytes,
    uint64_t neutral_prefix_bytes, int evolved, double eps,
    float* terminal, uint64_t terminal_stride, int capture
) {
    const int* life = lives + 7 * blockIdx.x;
    const int start = life[0], n = life[1], head_start = life[2], authority = life[6];
    const uint64_t byte_start = life[3], byte_count = life[4];
    const uint64_t offset = uint64_t(life[5]) * n_bytes + byte_start;
    inputs += byte_start;
    extern __shared__ float workspace[];
    __shared__ double reduction[REDUCTION_VALUES];
    float* state = workspace;
    float* next = workspace + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        state[i] = params[6 * (start + i) + 5];
    __syncthreads();
    uint64_t consumed = 0;
    const int index = head_start + threadIdx.x;
    // Exact softmax reuse is local to this shared readout and fresh life.
    double previous_logit = NAN;
    double previous_argument = NAN;
    double previous_exp = 0.0;
    double previous_total = NAN;
    float previous_probability = 0.0f;
    while (consumed < byte_count) {
        bool complete;
        const int d = codepoint_bytes(inputs + consumed, byte_count - consumed, &complete);
        for (int byte = 0; byte < d; ++byte) {
            if (byte > 0) {
                for (int i = threadIdx.x; i < n; i += blockDim.x) {
                    const int node = start + i;
                    next[i] = graph_tick(params + 6 * node, sources[2 * node],
                        sources[2 * node + 1], state, 0.5f, i);
                }
                // Every warp reads the updated shared readout immediately.
                __syncthreads();
                float* old = state; state = next; next = old;
            }
            const float source = graph_source(logit_sources[index], state, 0.5f);
            const double logit = double(logits[2 * index + 1])
                + double(logits[2 * index]) * (2.0 * double(source) - 1.0);
            if (!__syncthreads_and(logit == previous_logit)) {
                const double maximum = block_reduce<true>(logit, reduction);
                const double argument = logit - maximum;
                const bool same_argument = argument == previous_argument;
                const double unnormalized = same_argument ? previous_exp : exp(argument);
                previous_argument = argument;
                previous_exp = unnormalized;
                const double total = block_reduce<false>(unnormalized, reduction);
                // Uniform contamination preserves normalization and support.
                if (!same_argument || total != previous_total)
                    previous_probability =
                        float((1.0 - eps) * (unnormalized / total) + eps / BYTE_VALUES);
                previous_total = total;
            }
            previous_logit = logit;
            const uint64_t target = consumed + byte;
            traces[(offset + target) * BYTE_VALUES + threadIdx.x] = previous_probability;
            if (threadIdx.x == 0) {
                const float raw = evolved ? graph_source(authority, state, 0.5f) : 1.0f;
                authorities[offset + target] = isfinite(raw) ? fminf(1.0f, fmaxf(0.0f, raw)) : NAN;
            }
            // Readout consumers must finish before a later tick reuses state.
            __syncthreads();
        }
        // An unfinished suffix is never revealed, even to terminal lifecycle state.
        // Noncapture may skip only the final complete unit's unused feedback.
        if (!complete || (!capture && consumed + d == byte_count)) break;
        for (int byte = 0; byte < d; ++byte) {
            const uint64_t position = consumed + byte;
            for (int bit = 7; bit >= 0; --bit) {
                const float input = position < neutral_prefix_bytes ? 0.5f
                    : float((inputs[position] >> bit) & 1);
                for (int i = threadIdx.x; i < n; i += blockDim.x) {
                    const int index = start + i;
                    next[i] = graph_tick(params + 6 * index, sources[2 * index],
                        sources[2 * index + 1], state, input, i);
                }
                // A one-warp graph has no cross-warp recurrent dependencies.
                // Other warps do not read state again until the barrier below.
                if (n <= 32) __syncwarp();
                else __syncthreads();
                float* old = state; state = next; next = old;
            }
        }
        if (n <= 32) __syncthreads();
        consumed += d;
    }
    if (capture)
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            terminal[uint64_t(life[5]) * terminal_stride + i] = state[i];
}

__device__ __forceinline__ double observed(const float* traces, uint64_t sample, uint8_t byte) {
    return double(traces[sample * BYTE_VALUES + byte]);
}

// Only realized-target numerators are needed for NLL and replacement gains.
// Full categorical distributions remain resident in traces for identity and diagnostics.
// Positive prefix/suffix accumulation avoids subtracting nearly equal totals.
extern "C" __global__ void collective_sum(
    const float* traces, const float* authorities, const uint8_t* bytes,
    double* sums, double* residuals, uint64_t n_bytes, int rows
) {
    const uint64_t matrix = uint64_t(rows) * n_bytes;
    for (uint64_t byte = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         byte < n_bytes; byte += uint64_t(gridDim.x) * blockDim.x) {
        double q = 0.0, a = 0.0;
        double common = NAN;
        bool identical = true;
        for (int row = 0; row < rows; ++row) {
            const uint64_t i = uint64_t(row) * n_bytes + byte;
            residuals[i] = q; residuals[matrix + i] = a;
            const double weight = authorities[i];
            const double p = observed(traces, i, bytes[byte]);
            if (weight != 0.0) {
                if (a == 0.0) common = p;
                else identical &= common == p;
            }
            q += weight * p;
            a += weight;
        }
        sums[byte] = q;
        sums[n_bytes + byte] = a;
        // Exact equality, not a tolerance: duplicate votes have no marginal
        // effect even if their weighted numerator rounds during accumulation.
        sums[2 * n_bytes + byte] = identical ? common : NAN;
        q = 0.0; a = 0.0;
        for (int row = rows - 1; row >= 0; --row) {
            const uint64_t i = uint64_t(row) * n_bytes + byte;
            residuals[i] += q; residuals[matrix + i] += a;
            const double weight = authorities[i];
            q += weight * observed(traces, i, bytes[byte]);
            a += weight;
        }
    }
}

__device__ __forceinline__ void write_partial(double value, double* partials, uint64_t index) {
    __shared__ double work[REDUCTION_VALUES];
    const double total = block_reduce<false>(value, work);
    if (threadIdx.x == 0) partials[index] = total;
}

__device__ __forceinline__ double log_ratio(double newer, double older) {
    if (newer == older) return 0.0;
    const double delta = newer - older;
    // Do not let rounded delta/older become -1 on dominant-vote removal.
    return fabs(delta) <= 0.5 * older ? log1p(delta / older) : log(newer) - log(older);
}

// Exact leave-one-out loss minus guild loss, averaged over the whole context.
// Reuse positive residual sums: subtracting a dominant vote from guild totals
// would erase the remaining authority and incorrectly substitute uniform8.
extern "C" __global__ void collective_advantages(
    const float* traces, const float* authorities, const double* sums,
    const double* residuals, const uint8_t* bytes, double* partials,
    uint64_t n_bytes, int rows
) {
    const uint64_t row = uint64_t(blockIdx.y) * n_bytes;
    const uint64_t begin = uint64_t(blockIdx.x) * 1024;
    constexpr double uniform = 1.0 / BYTE_VALUES;
    constexpr double ln2 = 0.693147180559945309417232121458176568;
    double advantage = 0.0;
    for (uint64_t byte = begin + threadIdx.x; byte < n_bytes && byte < begin + 1024; byte += 256) {
        const double authority = authorities[row + byte];
        if (authority == 0.0) continue;
        const double p = observed(traces, row + byte, bytes[byte]);
        const double remaining_a = residuals[uint64_t(rows) * n_bytes + row + byte];
        double change;
        if (remaining_a == 0.0) {
            change = log_ratio(p, uniform);
        } else {
            if (p == sums[2 * n_bytes + byte]) continue;
            const double remaining_p = residuals[row + byte] / remaining_a;
            const double total_a = remaining_a + authority;
            const double delta = (authority / total_a) * (p - remaining_p);
            // log1p preserves weak but real effects; the fallback handles a
            // near-total probability collapse without rounding its ratio to -1.
            const double guild_p = (residuals[row + byte] + authority * p) / total_a;
            change = delta == 0.0 ? 0.0 : fabs(delta) <= 0.5 * remaining_p
                ? log1p(delta / remaining_p) : log_ratio(guild_p, remaining_p);
        }
        advantage += change / ln2;
    }
    write_partial(advantage, partials, uint64_t(blockIdx.y) * gridDim.x + blockIdx.x);
}

static constexpr int LIFE_NODES = 32;
static constexpr int LIFE_SENSORS = 6;
static constexpr int LIFE_HEADS = 7;

// Lifecycle ABI: [0,32) controller index, >=32 terminal predictor index;
// -2/-3/-4 constants as graph_common, -5-sensor_index external sensors.
__device__ __forceinline__ float life_source(
    int source, const float* state, const float* sensors, const float* predictor
) {
    if (source >= LIFE_NODES) return predictor[source - LIFE_NODES];
    if (source >= 0) return state[source];
    if (source <= -5) return sensors[-5 - source];
    return graph_source(source, state, 0.5f);
}

__device__ __forceinline__ double life_sigmoid(double x) {
    const double z = exp(-fabs(x));
    return x >= 0.0 ? 1.0 / (1.0 + z) : z / (1.0 + z);
}

// One complete warp per controller; every source reads old state, while heads
// read only the synchronously updated state. All policy decoding stays here.
extern "C" __global__ void collective_life(
    const float* params, const int* sources, const float* heads,
    const int* head_sources, const int* rows, const float* inputs,
    const float* terminal, uint64_t terminal_stride,
    float* output_state, double* actions
) {
    const uint64_t row = blockIdx.x;
    const int lane = threadIdx.x, n = rows[2 * row], body = rows[2 * row + 1];
    __shared__ float state[LIFE_NODES], next[LIFE_NODES];
    const float* row_inputs = inputs + row * (LIFE_NODES + LIFE_SENSORS);
    const float* sensors = row_inputs + LIFE_NODES;
    // Uncaptured sources are resolved to neutral on the host, never dereferenced.
    const float* predictor = terminal + (body < 0 ? 0 : uint64_t(body) * terminal_stride);
    state[lane] = row_inputs[lane];
    __syncwarp();
    if (lane < n) {
        const uint64_t index = row * LIFE_NODES + lane;
        const float* q = params + 6 * index;
        const float u = life_source(sources[2 * index], state, sensors, predictor);
        const float v = life_source(sources[2 * index + 1], state, sensors, predictor);
        const float f = (1.0f - u) * (1.0f - v) * q[0]
            + (1.0f - u) * v * q[1]
            + u * (1.0f - v) * q[2]
            + u * v * q[3];
        next[lane] = (1.0f - q[4]) * state[lane] + q[4] * f;
        output_state[index] = next[lane];
    }
    __syncwarp();
    if (lane < LIFE_HEADS) {
        const uint64_t index = row * LIFE_HEADS + lane;
        const double source = life_source(head_sources[index], next, sensors, predictor);
        const double raw = double(heads[2 * index + 1])
            + double(heads[2 * index]) * (2.0 * source - 1.0);
        actions[index] = lane == 4 || lane == 5
            ? fmax(raw, 0.0) + log1p(exp(-fabs(raw)))
            : (lane == 0 ? 0.5 : 0.0) + (lane == 1 ? 64.0 : 1.0) * life_sigmoid(raw);
    }
}

extern "C" __global__ void collective_gains(
    const float* residents, const float* resident_authorities, const double* sums,
    const double* residuals, const float* candidates, const float* candidate_authorities,
    const uint8_t* bytes, const int* comparisons, double* partials,
    uint64_t n_bytes, int rows, int evolved
) {
    const uint64_t row = blockIdx.y;
    const uint64_t candidate = uint64_t(comparisons[2 * row]) * n_bytes;
    const uint64_t victim = uint64_t(comparisons[2 * row + 1]) * n_bytes;
    const uint64_t begin = uint64_t(blockIdx.x) * 1024;
    double gain = 0.0;
    for (uint64_t byte = begin + threadIdx.x; byte < n_bytes && byte < begin + 1024; byte += 256) {
        const double pc = observed(candidates, candidate + byte, bytes[byte]);
        const double pv = observed(residents, victim + byte, bytes[byte]);
        double change;
        if (!evolved) {
            change = pc == pv ? 0.0 : log1p((pc - pv) / sums[byte]);
        } else {
            const double ac = candidate_authorities[candidate + byte];
            const double av = resident_authorities[victim + byte];
            const double rq = residuals[victim + byte];
            const double ra = residuals[uint64_t(rows) * n_bytes + victim + byte];
            const double old_a = ra + av, new_a = ra + ac;
            const double old_q = rq + av * pv, new_q = rq + ac * pc;
            if (old_a == 0.0 || new_a == 0.0) {
                const double old_p = old_a == 0.0 ? 1.0 / BYTE_VALUES : old_q / old_a;
                const double new_p = new_a == 0.0 ? 1.0 / BYTE_VALUES : new_q / new_a;
                change = log_ratio(new_p, old_p);
            } else if (ac == av) {
                change = pc == pv || ac == 0.0 ? 0.0 : log1p(ac * (pc - pv) / old_q);
                if (!isfinite(change)) change = log_ratio(new_q, old_q);
            } else if (ra == 0.0) {
                // A sole nonabstaining vote is independent of its weight scale.
                change = log_ratio(pc, pv);
            } else {
                const double old_p = old_q / old_a;
                const double residual_p = rq / ra;
                const double delta = (ac / new_a) * (pc - pv)
                    + (ra / old_a) * ((ac - av) / new_a) * (pv - residual_p);
                change = delta == 0.0 ? 0.0 : fabs(delta) <= 0.5 * old_p ? log1p(delta / old_p)
                    : log_ratio(new_q / new_a, old_p);
            }
        }
        gain += change / 0.693147180559945309417232121458176568;
    }
    write_partial(gain, partials, row * gridDim.x + blockIdx.x);
}

extern "C" __global__ void collective_losses(
    const float* traces, const double* sums, const uint8_t* bytes,
    double* partials, uint64_t n_bytes, int individual,
    uint64_t window_bytes, uint64_t start_byte, uint64_t end_byte
) {
    const uint64_t row = blockIdx.y;
    const uint64_t begin = uint64_t(blockIdx.x) * 1024;
    double loss = 0.0;
    for (uint64_t byte = begin + threadIdx.x; byte < n_bytes && byte < begin + 1024; byte += 256) {
        const uint64_t local_byte = byte % window_bytes;
        if (local_byte < start_byte || local_byte >= end_byte) continue;
        const double a = individual ? 1.0 : sums[n_bytes + byte];
        const double p = individual ? observed(traces, row * n_bytes + byte, bytes[byte])
            : (a == 0.0 ? 1.0 / BYTE_VALUES : sums[byte] / a);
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

extern "C" __global__ void collective_gather(
    const float* source, const float* source_authorities, float* dest, float* dest_authorities,
    const int* rows, uint64_t n_bytes, uint64_t count, uint64_t dest_offset
) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count * BYTE_VALUES; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t sample = i / BYTE_VALUES;
        const uint64_t source_sample = uint64_t(rows[sample / n_bytes]) * n_bytes + sample % n_bytes;
        dest[dest_offset * BYTE_VALUES + i] = source[source_sample * BYTE_VALUES + i % BYTE_VALUES];
        if (i % BYTE_VALUES == 0)
            dest_authorities[dest_offset + sample] = source_authorities[source_sample];
    }
}

__device__ __forceinline__ uint64_t avalanche(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Abstention has no observable private distribution; active identity includes
// every category, not merely the scoring target. Canonicalize signed zeros.
__device__ __forceinline__ float active_prediction(float raw, float authority) {
    return authority == 0.0f || raw == 0.0f ? 0.0f : raw;
}

extern "C" __global__ void collective_fingerprints(
    const float* traces, const float* authorities, uint64_t* hashes, uint64_t n_bytes
) {
    uint64_t h1 = 0, h2 = 0;
    const uint64_t row = uint64_t(blockIdx.x) * n_bytes;
    for (uint64_t value = threadIdx.x; value < n_bytes * BYTE_VALUES; value += 256) {
        const float authority = authorities[row + value / BYTE_VALUES];
        const uint64_t p = __float_as_uint(active_prediction(traces[row * BYTE_VALUES + value], authority));
        const uint64_t a = authority == 0.0f ? 0 : uint64_t(__float_as_uint(authority));
        h1 ^= avalanche(p ^ avalanche(a) ^ avalanche(value));
        h2 += avalanche(p + avalanche(a + 0x9e3779b97f4a7c15ULL) + avalanche(value));
    }
    __shared__ uint64_t first[256], second[256];
    first[threadIdx.x] = h1; second[threadIdx.x] = h2;
    __syncthreads();
    for (int width = 128; width > 0; width >>= 1) {
        if (threadIdx.x < width) {
            first[threadIdx.x] ^= first[threadIdx.x + width];
            second[threadIdx.x] += second[threadIdx.x + width];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        hashes[2 * blockIdx.x] = first[0]; hashes[2 * blockIdx.x + 1] = second[0];
    }
}

extern "C" __global__ void collective_equal(
    const float* left, const float* left_authorities, const float* right,
    const float* right_authorities, const int* comparisons, uint32_t* equal, uint64_t n_bytes
) {
    const uint64_t l = uint64_t(comparisons[2 * blockIdx.x]) * n_bytes;
    const uint64_t r = uint64_t(comparisons[2 * blockIdx.x + 1]) * n_bytes;
    uint32_t same = 1;
    // Check a whole 32-byte tile before synchronizing. Distinct rows usually
    // stop in the first tile; identical rows still compare every active value.
    for (uint64_t begin = 0; begin < n_bytes; begin += 32) {
        for (uint64_t byte = begin; byte < n_bytes && byte < begin + 32 && same; ++byte) {
            const float la = left_authorities[l + byte];
            const float ra = right_authorities[r + byte];
            const uint64_t value = byte * BYTE_VALUES + threadIdx.x;
            same &= la == ra;
            same &= active_prediction(left[l * BYTE_VALUES + value], la)
                 == active_prediction(right[r * BYTE_VALUES + value], ra);
        }
        if (!__syncthreads_and(same)) {
            if (threadIdx.x == 0) equal[blockIdx.x] = 0;
            return;
        }
    }
    if (threadIdx.x == 0) equal[blockIdx.x] = 1;
}
