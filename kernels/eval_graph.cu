// One independent life/block, shared packed genotypes, synchronous state ticks.
// Source ABI: >=0 local node index, -1 previous input, -2 zero, -3 neutral,
// -4 one. Stable IDs are resolved on the host, never reinterpreted as offsets.
#include <math.h>
#include <stdint.h>

#include "graph_common.cuh"

extern "C" __global__ void eval_graph(
    const float* params, const int* sources, const int* lives,
    const uint8_t* bytes, double* results, int mask_input, double eps
) {
    const int life = blockIdx.x;
    const int start = lives[5 * life];
    const int n = lives[5 * life + 1];
    const int output = lives[5 * life + 2];
    bytes += lives[5 * life + 3];
    const int n_bytes = lives[5 * life + 4];
    extern __shared__ float workspace[];
    float* state = workspace;
    float* next = workspace + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        state[i] = params[6 * (start + i) + 5];
    }
    __syncthreads();
    float previous = 0.5f;
    double nll = 0.0;
    const int64_t n_bits = int64_t(n_bytes) * 8;
    for (int64_t bit = 0; bit < n_bits; ++bit) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int index = start + i;
            next[i] = graph_tick(params + 6 * index, sources[2 * index],
                sources[2 * index + 1], state, previous, i);
        }
        __syncthreads();
        // Only the readout/scorer observes the current target. All node updates
        // above have finished, and their only external input was previous.
        if (threadIdx.x == 0) {
            const double p = fmin(1.0 - eps, fmax(eps,
                double(graph_source(output, next, previous))));
            const int target = (bytes[bit >> 3] >> (7 - (bit & 7))) & 1;
            nll += target ? -log2(p) : -log2(1.0 - p);
        }
        __syncthreads();
        float* old = state;
        state = next;
        next = old;
        previous = mask_input ? 0.5f
            : float((bytes[bit >> 3] >> (7 - (bit & 7))) & 1);
    }
    if (threadIdx.x == 0) results[life] = n_bytes ? nll / double(n_bytes) : INFINITY;
}
