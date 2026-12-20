// metal/chrono_rng_utils.metal — Generic On-GPU Box-Muller Gaussian RNG & Coalesced Chunk-32 Permutation
// Part of Chrono (phystools/Chrono) — Zero task-specific dependencies.

#pragma once

static inline ulong hs_xorshift64_mtl(thread ulong& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ul;
}

struct Args_hypersim_rng_normal_f32 {
    device ulong* rng_state;
    device float* out_noise;
    uint B, A;
};

kernel void hypersim_rng_normal_f32(
    constant Args_hypersim_rng_normal_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint e = gid.x;
    if (e >= a.B) return;
    ulong s = a.rng_state[e];
    device float* dst = a.out_noise + ulong(e) * a.A;
    uint j = 0u;
    while (j < a.A) {
        float u1 = fmax((float(hs_xorshift64_mtl(s) >> 40) + 0.5f) * (1.0f / 16777216.0f), 1e-7f);
        float u2 = (float(hs_xorshift64_mtl(s) >> 40) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrt(-2.0f * log(u1));
        float th = 6.28318530718f * u2;
        dst[j++] = r * cos(th);
        if (j < a.A) dst[j++] = r * sin(th);
    }
    a.rng_state[e] = s;
}

struct Args_hypersim_gen_perm_f32 {
    device int* out_idx;
    uint TN, offset, stride;
};

kernel void hypersim_gen_perm_f32(
    constant Args_hypersim_gen_perm_f32& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    if (i >= a.TN) return;
    if (a.TN >= 1024u && (a.TN & 31u) == 0u) {
        uint n_chunks = a.TN >> 5;
        uint c_id = i >> 5;
        uint lane = i & 31u;
        ulong perm_c = (ulong(a.offset) + ulong(c_id) * ulong(a.stride)) % ulong(n_chunks);
        a.out_idx[i] = int((perm_c << 5) | lane);
        return;
    }
    ulong v = (ulong(a.offset) + ulong(i) * ulong(a.stride)) % ulong(a.TN);
    a.out_idx[i] = int(v);
}
