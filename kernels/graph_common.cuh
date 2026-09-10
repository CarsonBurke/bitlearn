#pragma once

// Source ABI: nonnegative local node index; -1 previous input; -2 zero;
// -3 neutral/dangling; -4 one. Host resolution preserves stable identities.
__device__ __forceinline__ float graph_source(int source, const float* state, float previous) {
    if (source >= 0) return state[source];
    if (source == -1) return previous;
    if (source == -2) return 0.0f;
    if (source == -4) return 1.0f;
    return 0.5f;
}

// Shared by production scoring and collective traces. Keep the unfused f32
// operation order identical, including the synchronous double-buffered state.
__device__ __forceinline__ float graph_tick(
    const float* q, int source_u, int source_v, const float* state,
    float previous, int node
) {
    const float u = graph_source(source_u, state, previous);
    const float v = graph_source(source_v, state, previous);
    const float f = (1.0f - u) * (1.0f - v) * q[0]
        + (1.0f - u) * v * q[1]
        + u * (1.0f - v) * q[2]
        + u * v * q[3];
    return (1.0f - q[4]) * state[node] + q[4] * f;
}
