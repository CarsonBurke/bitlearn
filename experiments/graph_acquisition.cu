// Read-only diagnostic, never linked into evolution. Arithmetic and ordering
// intentionally match kernels/eval_graph.cu; compile with --fmad=false.
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float acquisition_source(int source, const float* state, float previous) {
    if (source >= 0) return state[source];
    if (source == -1) return previous;
    if (source == -2) return 0.0f;
    if (source == -4) return 1.0f;
    return 0.5f;
}

// Life ABI: input offset, byte length, prefix bytes, mode, donor offset,
// score-target offset, trace offset (-1 disables). Modes: 0 normal reference,
// 1 full input mask, 2 correct prefix, 3 neutral prefix, 4 mismatched prefix.
// A separate scorer buffer makes target-only interventions possible. It is
// NEVER read by dynamics; prefix scoring is disabled in acquisition modes.
extern "C" __global__ void graph_acquisition(
    const float* params, const int* sources, const int* lives,
    const uint8_t* inputs, const uint8_t* targets, double* results,
    double* traces, int n, int output, double eps
) {
    const int life = blockIdx.x;
    const int* meta = lives + 7 * life;
    const uint8_t* bytes = inputs + meta[0];
    const int n_bytes = meta[1];
    const int prefix = meta[2];
    const int mode = meta[3];
    const uint8_t* donor = inputs + meta[4];
    const uint8_t* score = targets + meta[5];
    const int trace = meta[6];
    extern __shared__ float workspace[];
    float* state = workspace;
    float* next = workspace + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        state[i] = params[6 * i + 5];
    }
    __syncthreads();
    float previous = 0.5f;
    double nll = 0.0, early = 0.0, late = 0.0;
    const int64_t n_bits = int64_t(n_bytes) * 8;
    const int64_t boundary = int64_t(prefix) * 8;
    for (int64_t bit = 0; bit < n_bits; ++bit) {
        // Equalize the immediate input, NOT the internal acquired state. This
        // applies even to the masked-prefix arm; every query bit is real.
        if (mode >= 2 && bit == boundary && prefix > 0) {
            previous = float(bytes[prefix - 1] & 1);
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float u = acquisition_source(sources[2 * i], state, previous);
            const float v = acquisition_source(sources[2 * i + 1], state, previous);
            const float* q = params + 6 * i;
            const float f = (1.0f - u) * (1.0f - v) * q[0]
                + (1.0f - u) * v * q[1]
                + u * (1.0f - v) * q[2]
                + u * v * q[3];
            next[i] = (1.0f - q[4]) * state[i] + q[4] * f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const double p = fmin(1.0 - eps, fmax(eps,
                double(acquisition_source(output, next, previous))));
            if (trace >= 0) traces[int64_t(trace) + bit] = p;
            if (mode < 2 || bit >= boundary) {
                const int target = (score[bit >> 3] >> (7 - (bit & 7))) & 1;
                const double loss = target ? -log2(p) : -log2(1.0 - p);
                nll += loss;
                if (bit >= boundary) {
                    if (bit < boundary + 64 * 8) early += loss;
                    else late += loss;
                }
            }
        }
        __syncthreads();
        float* old = state;
        state = next;
        next = old;
        if (mode == 1 || (mode == 3 && bit < boundary)) previous = 0.5f;
        else {
            const uint8_t* revealed = mode == 4 && bit < boundary ? donor : bytes;
            previous = float((revealed[bit >> 3] >> (7 - (bit & 7))) & 1);
        }
    }
    if (threadIdx.x == 0) {
        // Raw NLL, normalized by the host using the explicitly scored bytes.
        results[3 * life] = nll;
        results[3 * life + 1] = early;
        results[3 * life + 2] = late;
    }
}
