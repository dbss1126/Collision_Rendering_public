/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

/*************************************************************************
Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto.  Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.
*************************************************************************/

#include "forward.h"
#include "raster_state.h"
#include "auxiliary.h"
#include "preprocess.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>

#include <cooperative_groups.h>
namespace cg = cooperative_groups;


namespace FORWARD {

__forceinline__ __device__ float ray_segment_trilinear_lipschitz(
    const float* __restrict__ geo,
    const float3 vox_c,
    const float vox_l,
    const float3 ro,
    const float3 rd,
    const float a,
    const float b)
{
    const float ell = b - a;
    if (ell <= 0.f)
        return 0.f;

    const float vox_l_inv = 1.f / vox_l;
    const float3 vox_min = vox_c - 0.5f * vox_l;
    const float3 q0 = (ro + a * rd - vox_min) * vox_l_inv;
    const float3 q1 = (ro + b * rd - vox_min) * vox_l_inv;

    const float x0 = fminf(1.f, fmaxf(0.f, q0.x));
    const float y0 = fminf(1.f, fmaxf(0.f, q0.y));
    const float z0 = fminf(1.f, fmaxf(0.f, q0.z));
    const float x1 = fminf(1.f, fmaxf(0.f, q1.x)) - x0;
    const float y1 = fminf(1.f, fmaxf(0.f, q1.y)) - y0;
    const float z1 = fminf(1.f, fmaxf(0.f, q1.z)) - z0;

    const float Ax = geo[0b100] - geo[0b000];
    const float Ay = geo[0b010] - geo[0b000];
    const float Az = geo[0b001] - geo[0b000];
    const float Axy = geo[0b110] - geo[0b100] - geo[0b010] + geo[0b000];
    const float Axz = geo[0b101] - geo[0b100] - geo[0b001] + geo[0b000];
    const float Ayz = geo[0b011] - geo[0b010] - geo[0b001] + geo[0b000];
    const float Axyz = geo[0b111] - geo[0b110] - geo[0b101] - geo[0b011]
                     + geo[0b100] + geo[0b010] + geo[0b001] - geo[0b000];

    float c1 = Ax * x1 + Ay * y1 + Az * z1;
    float c2 = 0.f;
    float c3 = 0.f;

    const float xy0 = x0 * y0;
    const float xy1 = x0 * y1 + x1 * y0;
    const float xy2 = x1 * y1;
    c1 += Axy * xy1;
    c2 += Axy * xy2;

    const float xz0 = x0 * z0;
    const float xz1 = x0 * z1 + x1 * z0;
    const float xz2 = x1 * z1;
    c1 += Axz * xz1;
    c2 += Axz * xz2;

    const float yz0 = y0 * z0;
    const float yz1 = y0 * z1 + y1 * z0;
    const float yz2 = y1 * z1;
    c1 += Ayz * yz1;
    c2 += Ayz * yz2;

    c1 += Axyz * (xy0 * z1 + xy1 * z0);
    c2 += Axyz * (xy1 * z1 + xy2 * z0);
    c3 += Axyz * xy2 * z1;

    const float q_at_0 = c1;
    const float q_at_1 = c1 + 2.f * c2 + 3.f * c3;
    float max_abs_q = fmaxf(fabsf(q_at_0), fabsf(q_at_1));
    if (fabsf(c3) > 1e-12f)
    {
        const float t_star = -c2 / (3.f * c3);
        if (t_star >= 0.f && t_star <= 1.f)
        {
            const float q_star = c1 + 2.f * c2 * t_star + 3.f * c3 * t_star * t_star;
            max_abs_q = fmaxf(max_abs_q, fabsf(q_star));
        }
    }

    return max_abs_q / ell;
}

// CUDA per-pixel ray/AABB Lipschitz accumulation.
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
rayLipschitzCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ vox_list,
    int W, int H,
    const int n_samp_per_vox,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float inside_only_radius,

    const uint2* __restrict__ bboxes,
    const float3* __restrict__ vox_centers,
    const float* __restrict__ vox_lengths,
    const float* __restrict__ geos,

    float* __restrict__ out_ray_lipschitz_sum,
    float* __restrict__ out_ray_lmax,
    int* __restrict__ out_ray_hit_count)
{
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    int thread_id = block.thread_rank();
    int tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };

    uint2 pix;
    uint32_t pix_id;
    float2 pixf;
    if (BLOCK_X % 8 == 0 && BLOCK_Y % 4 == 0)
    {
        int macro_x_num = BLOCK_X / 8;
        int macro_id = thread_id / 32;
        int macro_xid = macro_id % macro_x_num;
        int macro_yid = macro_id / macro_x_num;
        int micro_id = thread_id % 32;
        int micro_xid = micro_id % 8;
        int micro_yid = micro_id / 8;
        pix = { pix_min.x + macro_xid * 8 + micro_xid, pix_min.y + macro_yid * 4 + micro_yid};
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }
    else
    {
        pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }

    const bool inside = (pix.x < W) && (pix.y < H);
    bool done = !inside;

    float3 ro, rd, rd_inv;
    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
    ro = last_col_3x4(c2w_matrix);
    rd = rd_raw * (1.f / rd_norm);
    rd_inv = {1.f / rd.x, 1.f / rd.y, 1.f / rd.z};
    const uint32_t pix_quad_id = compute_ray_quadrant_id(rd);

    uint2 range = ranges[tile_id];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;

    __shared__ int collected_quad_id[BLOCK_SIZE];
    __shared__ uint2 collected_bbox[BLOCK_SIZE];
    __shared__ float3 collected_vox_c[BLOCK_SIZE];
    __shared__ float collected_vox_l[BLOCK_SIZE];
    __shared__ float collected_geo_params[BLOCK_SIZE * 8];

    float ray_lipschitz_sum = 0.f;
    float ray_lmax = 0.f;
    int hit_count = 0;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        int progress = i * BLOCK_SIZE + thread_id;
        if (range.x + progress < range.y)
        {
            uint32_t order_val = vox_list[range.x + progress];
            uint32_t vox_id = decode_order_val_4_vox_id(order_val);
            uint32_t quad_id = decode_order_val_4_quadrant_id(order_val);
            collected_quad_id[thread_id] = quad_id;
            collected_bbox[thread_id] = bboxes[vox_id];
            collected_vox_c[thread_id] = vox_centers[vox_id];
            collected_vox_l[thread_id] = vox_lengths[vox_id];
            for (int k=0; k<8; ++k)
                collected_geo_params[thread_id*8 + k] = geos[vox_id*8 + k];
        }
        block.sync();

        const int end_j = min(BLOCK_SIZE, toDo);
        for (int j = 0; !done && j < end_j; j++)
        {
            if (!pix_in_bbox(pix, collected_bbox[j]) || pix_quad_id != collected_quad_id[j])
                continue;

            const float2 ab = ray_aabb(collected_vox_c[j], collected_vox_l[j], ro, rd_inv);
            float a = max(ab.x, 0.f);
            float b = ab.y;
            if (!clip_inside_radius(a, b, inside_only_radius))
                continue;

            if (a <= b)
            {
                const float ell = b - a;
                const float step_sz = ell * (1.f / (float)n_samp_per_vox);
                const float lray = ray_segment_trilinear_lipschitz(
                    collected_geo_params + j*8,
                    collected_vox_c[j],
                    collected_vox_l[j],
                    ro,
                    rd,
                    a,
                    b);
                ray_lipschitz_sum += lray * ell * step_sz;
                ray_lmax = max(ray_lmax, lray);
                hit_count += 1;
            }
        }
        block.sync();
    }

    if (inside)
    {
        out_ray_lipschitz_sum[pix_id] = ray_lipschitz_sum;
        out_ray_lmax[pix_id] = ray_lmax;
        out_ray_hit_count[pix_id] = hit_count;
    }
}

#include "alpha_center_grad.cuh"

constexpr int ANGULAR_TAU_THREADS = 256;
constexpr int ANGULAR_TAU_OPT_MAX_RADIAL_BINS = 256;
// 64M entries = 256 MB per buffer (e.g. 512x512 image with 256 bins).
constexpr int64_t ANGULAR_SCATTER_MAX_ENTRIES = (int64_t)1 << 26;
constexpr int BOUND_ALPHA_THREADS = 256;

__global__ void __launch_bounds__(BOUND_ALPHA_THREADS)
boundAlphaUpperPartialCUDA(
    const float* __restrict__ rendered_alpha,
    const float* __restrict__ tau_error_map,
    const int N,
    float* __restrict__ partial_max)
{
    const int tid = threadIdx.x;
    const int global_id = blockIdx.x * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.x;

    __shared__ float shared_max[BOUND_ALPHA_THREADS];

    float local_max = 0.f;
    for (int i = global_id; i < N; i += stride)
    {
        const float alpha = rendered_alpha[i];
        const float exp_neg_tau_hat = fmaxf(1.f - alpha, 0.f);
        float alpha_upper = 1.f - exp_neg_tau_hat * expf(-tau_error_map[i]);
        alpha_upper = fminf(1.f, fmaxf(0.f, alpha_upper));
        local_max = fmaxf(local_max, alpha_upper);
    }

    shared_max[tid] = local_max;
    __syncthreads();

    for (int offset = BOUND_ALPHA_THREADS / 2; offset > 0; offset >>= 1)
    {
        if (tid < offset)
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + offset]);
        __syncthreads();
    }

    if (tid == 0)
        partial_max[blockIdx.x] = shared_max[0];
}

// CUDA radial-shell angular correction. One block owns one spherical pixel and
// reduces the max voxel Lipschitz value inside each radial shell/cone.
__global__ void __launch_bounds__(ANGULAR_TAU_THREADS)
angularTauErrorLegacyCUDA(
    int W, int H,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float inside_only_radius,
    const int radial_bins,
    const float angular_delta,
    const int P,

    const float3* __restrict__ voxel_centers,
    const float* __restrict__ voxel_lipschitz,
    const float voxel_half_diag,

    float* __restrict__ out_tau_error,
    int* __restrict__ out_hit_count)
{
    const int pix_id = blockIdx.x;
    if (pix_id >= W * H)
        return;

    const int tid = threadIdx.x;
    const int x = pix_id % W;
    const int y = pix_id / W;
    const float2 pixf = make_float2((float)x, (float)y);

    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
    const float3 center_dir = rd_raw * (1.f / rd_norm);
    const float3 ro = last_col_3x4(c2w_matrix);

    const float R = fmaxf(inside_only_radius, 0.f);
    const int bins = max(radial_bins, 1);
    const float inv_bins = 1.f / (float)bins;
    const float safe_delta = fmaxf(0.f, angular_delta);
    const float angular_scale = 2.f * sinf(0.5f * safe_delta);

    __shared__ float shared_G[ANGULAR_TAU_THREADS];
    __shared__ int shared_hits[ANGULAR_TAU_THREADS];

    float eps = 0.f;
    int total_hits = 0;

    for (int bin = 0; bin < bins; ++bin)
    {
        const float r0 = R * (float)bin * inv_bins;
        const float r1 = R * (float)(bin + 1) * inv_bins;
        float local_G = 0.f;
        int local_hits = 0;

        for (int i = tid; i < P; i += blockDim.x)
        {
            const float3 shifted = voxel_centers[i] - ro;
            const float d = sqrtf(dot(shifted, shifted));
            const bool radial_hit =
                (d + voxel_half_diag >= r0) &&
                (fmaxf(d - voxel_half_diag, 0.f) <= r1);
            if (!radial_hit)
                continue;

            bool angular_hit = d <= voxel_half_diag;
            if (!angular_hit)
            {
                const float inv_d = 1.f / d;
                const float center_cos = fminf(1.f, fmaxf(-1.f, dot(shifted, center_dir) * inv_d));
                const float beta = asinf(fminf(1.f, voxel_half_diag * inv_d));
                const float cos_threshold = cosf(fminf(PI_F, safe_delta + beta));
                angular_hit = center_cos >= cos_threshold;
            }

            if (angular_hit)
            {
                local_G = fmaxf(local_G, voxel_lipschitz[i]);
                local_hits += 1;
            }
        }

        shared_G[tid] = local_G;
        shared_hits[tid] = local_hits;
        __syncthreads();

        for (int stride = ANGULAR_TAU_THREADS / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
            {
                shared_G[tid] = fmaxf(shared_G[tid], shared_G[tid + stride]);
                shared_hits[tid] += shared_hits[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            const float shell_weight = 0.5f * (r1 * r1 - r0 * r0);
            eps += shared_G[0] * shell_weight;
            total_hits += shared_hits[0];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        out_tau_error[pix_id] = angular_scale * eps;
        out_hit_count[pix_id] = total_hits;
    }
}

// Shared by the gather and scatter angular kernels so the per-pixel bin sum
// compiles to the same instructions (FMA contraction included) in both.
__device__ __noinline__ void angular_tau_sum_bins(
    const float* G, const int* hits, const int stride,
    const float R, const int bins, const float angular_scale,
    float* out_tau_error, int* out_hit_count)
{
    const float inv_bins = 1.f / (float)bins;
    float eps = 0.f;
    int total_hits = 0;
    for (int bin = 0; bin < bins; ++bin)
    {
        const float r0 = R * (float)bin * inv_bins;
        const float r1 = R * (float)(bin + 1) * inv_bins;
        const float shell_weight = 0.5f * (r1 * r1 - r0 * r0);
        eps += G[bin * stride] * shell_weight;
        total_hits += hits[bin * stride];
    }
    *out_tau_error = angular_scale * eps;
    *out_hit_count = total_hits;
}

// Exact work-reordered angular correction. Unlike the legacy kernel, each
// candidate's distance and cone test are computed once per pixel instead of
// once per radial bin. Per-bin maxima and hit counts retain the same tests.
__global__ void __launch_bounds__(ANGULAR_TAU_THREADS)
angularTauErrorCUDA(
    int W, int H,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float inside_only_radius,
    const int radial_bins,
    const float angular_delta,
    const int P,

    const float3* __restrict__ voxel_centers,
    const float* __restrict__ voxel_lipschitz,
    const float voxel_half_diag,

    float* __restrict__ out_tau_error,
    int* __restrict__ out_hit_count)
{
    const int pix_id = blockIdx.x;
    if (pix_id >= W * H)
        return;

    const int tid = threadIdx.x;
    const int x = pix_id % W;
    const int y = pix_id / W;
    const float2 pixf = make_float2((float)x, (float)y);

    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
    const float3 center_dir = rd_raw * (1.f / rd_norm);
    const float3 ro = last_col_3x4(c2w_matrix);

    const float R = fmaxf(inside_only_radius, 0.f);
    const int bins = max(radial_bins, 1);
    const float inv_bins = 1.f / (float)bins;
    const float safe_delta = fmaxf(0.f, angular_delta);
    const float angular_scale = 2.f * sinf(0.5f * safe_delta);

    __shared__ float shared_G[ANGULAR_TAU_OPT_MAX_RADIAL_BINS];
    __shared__ int shared_hits[ANGULAR_TAU_OPT_MAX_RADIAL_BINS];

    if (tid < bins)
    {
        shared_G[tid] = 0.f;
        shared_hits[tid] = 0;
    }
    __syncthreads();

    for (int i = tid; i < P; i += blockDim.x)
    {
        const float3 shifted = voxel_centers[i] - ro;
        const float d = sqrtf(dot(shifted, shifted));
        const float radial_near = fmaxf(d - voxel_half_diag, 0.f);
        if (radial_near > R)
            continue;

        bool angular_hit = d <= voxel_half_diag;
        if (!angular_hit)
        {
            const float inv_d = 1.f / d;
            const float center_cos = fminf(
                1.f, fmaxf(-1.f, dot(shifted, center_dir) * inv_d));
            const float beta = asinf(fminf(1.f, voxel_half_diag * inv_d));
            const float cos_threshold = cosf(fminf(PI_F, safe_delta + beta));
            angular_hit = center_cos >= cos_threshold;
        }
        if (!angular_hit)
            continue;

        const float radial_far = d + voxel_half_diag;
        const float lipschitz = fmaxf(voxel_lipschitz[i], 0.f);
        for (int bin = 0; bin < bins; ++bin)
        {
            const float r0 = R * (float)bin * inv_bins;
            const float r1 = R * (float)(bin + 1) * inv_bins;
            const bool radial_hit =
                (radial_far >= r0) &&
                (radial_near <= r1);
            if (!radial_hit)
                continue;

            atomicMax(
                reinterpret_cast<int*>(&shared_G[bin]),
                __float_as_int(lipschitz));
            atomicAdd(&shared_hits[bin], 1);
        }
    }
    __syncthreads();

    if (tid == 0)
        angular_tau_sum_bins(
            shared_G, shared_hits, 1, R, bins, angular_scale,
            &out_tau_error[pix_id], &out_hit_count[pix_id]);
}

// Scatter variant of angularTauErrorCUDA for spherical cameras. Each block
// owns one candidate voxel, bounds the pixels its angular cone can reach on
// the equirectangular image (conservatively padded), and runs exactly the
// same per-pixel radial/cone tests there, max-reducing into per-pixel,
// per-bin global buffers. angularTauFinalizeCUDA then sums the bins in the
// same order as the gather kernel, so results are identical while the work
// drops from (pixels x candidates) to roughly the cone footprints.
constexpr int ANGULAR_SCATTER_THREADS = 128;
constexpr float ANGULAR_SCATTER_PAD_RAD = 1e-3f;

__global__ void __launch_bounds__(ANGULAR_SCATTER_THREADS)
angularTauScatterCUDA(
    int W, int H,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float inside_only_radius,
    const int radial_bins,
    const float angular_delta,
    const int P,

    const float3* __restrict__ voxel_centers,
    const float* __restrict__ voxel_lipschitz,
    const float voxel_half_diag,

    float* __restrict__ bin_G,
    int* __restrict__ bin_hits)
{
    const int i = blockIdx.x;
    if (i >= P)
        return;
    const int tid = threadIdx.x;

    const float3 ro = last_col_3x4(c2w_matrix);
    const float R = fmaxf(inside_only_radius, 0.f);
    const int bins = max(radial_bins, 1);
    const float inv_bins = 1.f / (float)bins;
    const float safe_delta = fmaxf(0.f, angular_delta);

    const float3 shifted = voxel_centers[i] - ro;
    const float d = sqrtf(dot(shifted, shifted));
    const float radial_near = fmaxf(d - voxel_half_diag, 0.f);
    if (radial_near > R)
        return;
    const bool inside = d <= voxel_half_diag;

    // Conservative pixel rectangle covering the cone (only used to skip
    // pixels; every visited pixel still runs the exact test below).
    int x_lo = 0, x_count = W, y_lo = 0, y_hi = H - 1;
    if (!inside)
    {
        const float beta_bound = asinf(fminf(1.f, voxel_half_diag / d));
        const float cone = safe_delta + beta_bound + ANGULAR_SCATTER_PAD_RAD;
        if (cone < 0.5f * PI_F)
        {
            // World -> camera rotation is the transpose of c2w's rotation.
            const float3 v = {
                c2w_matrix[0] * shifted.x + c2w_matrix[4] * shifted.y + c2w_matrix[8] * shifted.z,
                c2w_matrix[1] * shifted.x + c2w_matrix[5] * shifted.y + c2w_matrix[9] * shifted.z,
                c2w_matrix[2] * shifted.x + c2w_matrix[6] * shifted.y + c2w_matrix[10] * shifted.z
            };
            const float v_norm = sqrtf(dot(v, v));
            const float phi_c = asinf(fminf(1.f, fmaxf(-1.f, v.y / v_norm)));
            const float theta_c = atan2f(v.x, v.z);
            const float y_scale = (float)H / PI_F;
            y_lo = max(0, (int)floorf((phi_c - cone) * y_scale + cy - 0.5f) - 1);
            y_hi = min(H - 1, (int)ceilf((phi_c + cone) * y_scale + cy - 0.5f) + 1);
            if (fabsf(phi_c) + cone < 0.5f * PI_F - ANGULAR_SCATTER_PAD_RAD)
            {
                const float half_lon = asinf(fminf(1.f, sinf(cone) / cosf(fabsf(phi_c))))
                    + ANGULAR_SCATTER_PAD_RAD;
                const float x_scale = (float)W / TWO_PI_F;
                const int xa = (int)floorf((theta_c - half_lon) * x_scale + cx - 0.5f) - 1;
                const int xb = (int)ceilf((theta_c + half_lon) * x_scale + cx - 0.5f) + 1;
                if (xb - xa + 1 < W)
                {
                    x_lo = xa;
                    x_count = xb - xa + 1;
                }
            }
        }
    }
    if (y_hi < y_lo)
        return;

    const float radial_far = d + voxel_half_diag;
    const float lipschitz = fmaxf(voxel_lipschitz[i], 0.f);
    const int total = x_count * (y_hi - y_lo + 1);
    for (int k = tid; k < total; k += blockDim.x)
    {
        int x = x_lo + (k % x_count);
        x = ((x % W) + W) % W;
        const int y = y_lo + k / x_count;
        const float2 pixf = make_float2((float)x, (float)y);

        // Identical to angularTauErrorCUDA's per-pixel direction and test.
        const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
        const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
        const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
        const float3 center_dir = rd_raw * (1.f / rd_norm);

        bool angular_hit = inside;
        if (!angular_hit)
        {
            const float inv_d = 1.f / d;
            const float center_cos = fminf(
                1.f, fmaxf(-1.f, dot(shifted, center_dir) * inv_d));
            const float beta = asinf(fminf(1.f, voxel_half_diag * inv_d));
            const float cos_threshold = cosf(fminf(PI_F, safe_delta + beta));
            angular_hit = center_cos >= cos_threshold;
        }
        if (!angular_hit)
            continue;

        const int pix_id = y * W + x;
        for (int bin = 0; bin < bins; ++bin)
        {
            const float r0 = R * (float)bin * inv_bins;
            const float r1 = R * (float)(bin + 1) * inv_bins;
            const bool radial_hit =
                (radial_far >= r0) &&
                (radial_near <= r1);
            if (!radial_hit)
                continue;

            atomicMax(
                reinterpret_cast<int*>(&bin_G[(size_t)pix_id * bins + bin]),
                __float_as_int(lipschitz));
            atomicAdd(&bin_hits[(size_t)pix_id * bins + bin], 1);
        }
    }
}

__global__ void angularTauFinalizeCUDA(
    int W, int H,
    const float inside_only_radius,
    const int radial_bins,
    const float angular_delta,
    const float* __restrict__ bin_G,
    const int* __restrict__ bin_hits,
    float* __restrict__ out_tau_error,
    int* __restrict__ out_hit_count)
{
    const int pix_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix_id >= W * H)
        return;

    const float R = fmaxf(inside_only_radius, 0.f);
    const int bins = max(radial_bins, 1);
    const float safe_delta = fmaxf(0.f, angular_delta);
    const float angular_scale = 2.f * sinf(0.5f * safe_delta);
    angular_tau_sum_bins(
        &bin_G[(size_t)pix_id * bins], &bin_hits[(size_t)pix_id * bins], 1,
        R, bins, angular_scale,
        &out_tau_error[pix_id], &out_hit_count[pix_id]);
}

// CUDA sparse voxel rendering.
template <bool need_depth, bool need_distortion, bool need_normal, bool track_max_w,
          int n_samp>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ vox_list,
    int W, int H,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float bg_color,
    const float inside_only_radius,

    const uint2* __restrict__ bboxes,
    const float3* __restrict__ vox_centers,
    const float* __restrict__ vox_lengths,
    const float* __restrict__ geos,
    const float3* __restrict__ rgbs,

    uint32_t* __restrict__ tile_last,
    uint32_t* __restrict__ n_contrib,

    float* __restrict__ out_color,
    float* __restrict__ out_depth,
    float* __restrict__ out_normal,
    float* __restrict__ out_T,
    float* __restrict__ max_w)
{
    // Identify current tile and associated min/max pixel range.
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    int thread_id = block.thread_rank();
    int tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };

    uint2 pix;
    uint32_t pix_id;
    float2 pixf;
    if (BLOCK_X % 8 == 0 && BLOCK_Y % 4 == 0)
    {
        // Pack the warp threads into a 4x8 macro blocks.
        // It could reduce idle warp threads as the voxels to render
        // are more coherent in 4x8 than 2x16 rectangle.
        int macro_x_num = BLOCK_X / 8;
        int macro_id = thread_id / 32;
        int macro_xid = macro_id % macro_x_num;
        int macro_yid = macro_id / macro_x_num;
        int micro_id = thread_id % 32;
        int micro_xid = micro_id % 8;
        int micro_yid = micro_id / 8;
        pix = { pix_min.x + macro_xid * 8 + micro_xid, pix_min.y + macro_yid * 4 + micro_yid};
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }
    else
    {
        pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }

    // Compute camera info.
    float3 ro, rd, rd_inv;
    float rd_norm_inv;
    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
    rd_norm_inv = 1.f / rd_norm;
    ro = last_col_3x4(c2w_matrix);
    rd = rd_raw * rd_norm_inv;
    rd_inv = {1.f/ rd.x, 1.f / rd.y, 1.f / rd.z};

    const uint32_t pix_quad_id = compute_ray_quadrant_id(rd);

    // Check if this thread is associated with a valid pixel or outside.
    bool inside = (pix.x < W) && (pix.y < H);
    // Done threads can help with fetching, but don't rasterize
    bool done = !inside;

    // Load start/end range of IDs to process in BinningState.
    uint2 range = ranges[tile_id];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;

    // Init the last non-occluded range index of the tile.
    if (thread_id == 0)
        tile_last[tile_id] = range.x;

    // Allocate storage for batches of collectively fetched data.
    // 3090Ti shared memory per-block statistic:
    //   total shared memory      = 49152 bytes
    //   shared memory per-thread = 49152/BLOCK_SIZE = 192 bytes
    //                            = 48 int or float
    __shared__ int collected_vox_id[BLOCK_SIZE];
    __shared__ int collected_quad_id[BLOCK_SIZE];
    __shared__ uint2 collected_bbox[BLOCK_SIZE];
    __shared__ float3 collected_vox_c[BLOCK_SIZE];
    __shared__ float collected_vox_l[BLOCK_SIZE];
    __shared__ float collected_geo_params[BLOCK_SIZE * 8];
    __shared__ float3 collected_rgb[BLOCK_SIZE];

    // Initialize helper variables.
    float T = 1.f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float3 C = {0.f, 0.f, 0.f};
    float3 N = {0.f, 0.f, 0.f};
    float D = 0.f;
    int D_med_vox_id = -1;
    float D_med_T;
    float D_med = 0.f;
    float Ddist = 0.f;
    int j_lst[BLOCK_SIZE];

    // Iterate over batches until all done or range is complete.
    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing.
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE)
            break;

        // Collectively fetch batch of voxel data from global to shared.
        int progress = i * BLOCK_SIZE + thread_id;
        if (range.x + progress < range.y)
        {
            uint32_t order_val = vox_list[range.x + progress];
            uint32_t vox_id = decode_order_val_4_vox_id(order_val);
            uint32_t quad_id = decode_order_val_4_quadrant_id(order_val);
            collected_vox_id[thread_id] = vox_id;
            collected_quad_id[thread_id] = quad_id;
            collected_bbox[thread_id] = bboxes[vox_id];
            collected_vox_c[thread_id] = vox_centers[vox_id];
            collected_vox_l[thread_id] = vox_lengths[vox_id];
            for (int k=0; k<8; ++k)
                collected_geo_params[thread_id*8 + k] = geos[vox_id*8 + k];
            collected_rgb[thread_id] = rgbs[vox_id];
        }
        block.sync();

        // Iterate over current batch.
        const int end_j = min(BLOCK_SIZE, toDo);
        int j_lst_top = -1;
        for (int j = 0; !done && j < end_j; j++)
        {
            // Check if the pixel in the projected bbox region.
            // Check if the quadrant id match the pixel.
            if (!pix_in_bbox(pix, collected_bbox[j]) || pix_quad_id != collected_quad_id[j])
                continue;

            // Compute ray aabb intersection
            const float3 vox_c = collected_vox_c[j];
            const float vox_l = collected_vox_l[j];
            const float2 ab = ray_aabb(vox_c, vox_l, ro, rd_inv);
            float a = ab.x;
            float b = ab.y;
            if (!clip_inside_radius(a, b, inside_only_radius))
                continue;  // Skip if no intersection.

            j_lst_top += 1;
            j_lst[j_lst_top] = j;
        }

        int contributor_inc = 0;
        for (int jj = 0; !done && jj <= j_lst_top; jj++)
        {
            int j = j_lst[jj];
            const int vox_id = collected_vox_id[j];

            // Keep track of current position in range.
            contributor_inc = j + 1;

            // Compute ray aabb intersection
            const float3 vox_c = collected_vox_c[j];
            const float vox_l = collected_vox_l[j];
            const float2 ab = ray_aabb(vox_c, vox_l, ro, rd_inv);
            float a = ab.x;
            float b = ab.y;
            if (!clip_inside_radius(a, b, inside_only_radius))
                continue;

            float geo_params[8];
            for (int k=0; k<8; ++k)
                geo_params[k] = collected_geo_params[j*8 + k];

            // Compute volume density
            float vol_int = 0.f;
            float interp_w[8];
            float local_alphas[n_samp];

            // Quadrature integral from trilinear sampling.
            float vox_l_inv = 1.f / vox_l;
            const float step_sz = (b - a) * (1.f / n_samp);
            const float3 step = step_sz * rd;
            float3 pt = ro + (a + 0.5f * step_sz) * rd;
            float3 qt = (pt - (vox_c - 0.5f * vox_l)) * vox_l_inv;
            const float3 qt_step = step * vox_l_inv;

            #pragma unroll
            for (int k=0; k<n_samp; k++, qt=qt+qt_step)
            {
                tri_interp_weight(qt, interp_w);
                float d = 0.f;
                for (int iii=0; iii<8; ++iii)
                    d += geo_params[iii] * interp_w[iii];

                const float local_vol_int = STEP_SZ_SCALE * step_sz * exp_linear_11(d);
                vol_int += local_vol_int;

                if (need_depth && n_samp > 1)
                    local_alphas[k] = min(MAX_ALPHA, 1.f - expf(-local_vol_int));
            }

            // Compute alpha from volume integral.
            float alpha = min(MAX_ALPHA, 1.f - expf(-vol_int));
            if (alpha < MIN_ALPHA)
                continue;

            // Accumulate to the pixel.
            float pt_w = T * alpha;
            C = C + pt_w * collected_rgb[j];

            if (need_depth)
            {
                // Mean depth
                float dval;
                if (n_samp == 3)
                {
                    float step_sz = 0.3333333f * (b - a);
                    float a0 = local_alphas[0], a1 = local_alphas[1], a2 = local_alphas[2];
                    float t0 = a + 0.5f * step_sz;
                    float t1 = a + 1.5f * step_sz;
                    float t2 = a + 2.5f * step_sz;
                    dval = a0*t0 + (1.f-a0)*a1*t1 + (1.f-a0)*(1.f-a1)*a2*t2;
                }
                else if (n_samp == 2)
                {
                    float step_sz = 0.5f * (b - a);
                    float a0 = local_alphas[0], a1 = local_alphas[1];
                    float t0 = a + 0.5f * step_sz;
                    float t1 = a + 1.5f * step_sz;
                    dval = a0*t0 + (1.f-a0)*a1*t1;
                }
                else
                {
                    dval = alpha * 0.5f * (a + b);
                }
                D = D + T * dval;

                // Median depth
                if (T > 0.5f)
                {
                    D_med_vox_id = vox_id;
                    D_med_T = T;
                }
            }

            // Distortion depth
            if (need_distortion)
                Ddist = Ddist + pt_w * 0.5f * (depth_contracted(a) + depth_contracted(b));

            // Normal
            if (need_normal)
            {
                const float lin_nx = (
                    (geo_params[0b100] + geo_params[0b101] + geo_params[0b110] + geo_params[0b111]) -
                    (geo_params[0b000] + geo_params[0b001] + geo_params[0b010] + geo_params[0b011]));
                const float lin_ny = (
                    (geo_params[0b010] + geo_params[0b011] + geo_params[0b110] + geo_params[0b111]) -
                    (geo_params[0b000] + geo_params[0b001] + geo_params[0b100] + geo_params[0b101]));
                const float lin_nz = (
                    (geo_params[0b001] + geo_params[0b011] + geo_params[0b101] + geo_params[0b111]) -
                    (geo_params[0b000] + geo_params[0b010] + geo_params[0b100] + geo_params[0b110]));
                const float3 lin_n = make_float3(lin_nx, lin_ny, lin_nz);
                const float r_lin = safe_rnorm(lin_n);
                N = N + pt_w * r_lin * lin_n;
            }

            T *= (1.f - alpha);
            done |= (T < EARLY_STOP_T);

            // Keep track of last range entry to update this pixel.
            last_contributor = contributor + contributor_inc;

            // Keep track of the maxiumum importance weight of each voxel.
            if (track_max_w)
                atomicMax(((int*)max_w) + vox_id, *((int*)(&pt_w)));
        }
        contributor += done ? contributor_inc : end_j;
    }

    if (need_depth && inside && D_med_vox_id != -1)
    {
        // Finest sampling of median depth
        const int n_samp_dmed = 16;

        float3 vox_c = vox_centers[D_med_vox_id];
        float vox_l = vox_lengths[D_med_vox_id];
        float geo_params[8];
        for (int k=0; k<8; ++k)
            geo_params[k] = geos[D_med_vox_id*8 + k];
        const float2 ab = ray_aabb(vox_c, vox_l, ro, rd_inv);
        float a = ab.x;
        float b = ab.y;
        if (clip_inside_radius(a, b, inside_only_radius))
        {
            float vox_l_inv = 1.f / vox_l;
            const float step_sz = (b - a) * (1.f / n_samp_dmed);
            const float3 step = step_sz * rd;
            float3 pt = ro + (a + 0.5f * step_sz) * rd;
            float3 qt = (pt - (vox_c - 0.5f * vox_l)) * vox_l_inv;
            const float3 qt_step = step * vox_l_inv;

            D_med = a - 0.5f * step_sz;
            for (int k=0; k<n_samp_dmed && D_med_T > 0.5f; k++, qt=qt+qt_step)
            {
                D_med += step_sz;

                float interp_w[8];
                tri_interp_weight(qt, interp_w);
                float d = 0.f;
                for (int iii=0; iii<8; ++iii)
                    d += geo_params[iii] * interp_w[iii];

                const float vol_int = STEP_SZ_SCALE * step_sz * exp_linear_11(d);

                D_med_T *= expf(-vol_int);
            }
        }
    }

    // All threads that treat valid pixel write out their final
    // rendering data to the frame and auxiliary buffers.
    if (inside)
    {
        n_contrib[pix_id] = last_contributor;
        out_color[0 * H * W + pix_id] = C.x + T * bg_color;
        out_color[1 * H * W + pix_id] = C.y + T * bg_color;
        out_color[2 * H * W + pix_id] = C.z + T * bg_color;
        out_T[pix_id] = T;  // Equal to (1 - alpha).
        if (need_depth)
        {
            out_depth[pix_id] = D * rd_norm_inv;
            out_depth[H * W * 2 + pix_id] = D_med * rd_norm_inv;
        }
        if (need_distortion)
        {
            out_depth[H * W + pix_id] = Ddist;
        }
        if (need_normal)
        {
            out_normal[0 * H * W + pix_id] = N.x;
            out_normal[1 * H * W + pix_id] = N.y;
            out_normal[2 * H * W + pix_id] = N.z;
        }
        atomicMax(tile_last + tile_id, range.x + last_contributor);
    }
}


#ifndef FwRendFunc
// Dirty trick. The argument name must be aligned with FORWARD::render.
#define FwRendFunc(...) \
    ( \
        (need_depth && need_distortion && need_normal && track_max_w) ?\
            renderCUDA<true, true, true, true, __VA_ARGS__> :\
        (need_depth && need_distortion && need_normal && !track_max_w) ?\
            renderCUDA<true, true, true, false, __VA_ARGS__> :\
        (need_depth && need_distortion && !need_normal && track_max_w) ?\
            renderCUDA<true, true, false, true, __VA_ARGS__> :\
        (need_depth && need_distortion && !need_normal && !track_max_w) ?\
            renderCUDA<true, true, false, false, __VA_ARGS__> :\
        (need_depth && !need_distortion && need_normal && track_max_w) ?\
            renderCUDA<true, false, true, true, __VA_ARGS__> :\
        (need_depth && !need_distortion && need_normal && !track_max_w) ?\
            renderCUDA<true, false, true, false, __VA_ARGS__> :\
        (need_depth && !need_distortion && !need_normal && track_max_w) ?\
            renderCUDA<true, false, false, true, __VA_ARGS__> :\
        (need_depth && !need_distortion && !need_normal && !track_max_w) ?\
            renderCUDA<true, false, false, false, __VA_ARGS__> :\
        (!need_depth && need_distortion && need_normal && track_max_w) ?\
            renderCUDA<false, true, true, true, __VA_ARGS__> :\
        (!need_depth && need_distortion && need_normal && !track_max_w) ?\
            renderCUDA<false, true, true, false, __VA_ARGS__> :\
        (!need_depth && need_distortion && !need_normal && track_max_w) ?\
            renderCUDA<false, true, false, true, __VA_ARGS__> :\
        (!need_depth && need_distortion && !need_normal && !track_max_w) ?\
            renderCUDA<false, true, false, false, __VA_ARGS__> :\
        (!need_depth && !need_distortion && need_normal && track_max_w) ?\
            renderCUDA<false, false, true, true, __VA_ARGS__> :\
        (!need_depth && !need_distortion && need_normal && !track_max_w) ?\
            renderCUDA<false, false, true, false, __VA_ARGS__> :\
        (!need_depth && !need_distortion && !need_normal && track_max_w) ?\
            renderCUDA<false, false, false, true, __VA_ARGS__> :\
            renderCUDA<false, false, false, false, __VA_ARGS__> \
    )
#endif


// Lowest-level C interface for launching the CUDA.
void render(
    const dim3 tile_grid, const dim3 block,
    const uint2* ranges,
    const uint32_t* vox_list,
    const int n_samp_per_vox,
    int W, int H,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* c2w_matrix,
    const float bg_color,
    const float inside_only_radius,
    const bool need_depth,
    const bool need_distortion,
    const bool need_normal,

    const uint2* bboxes,
    const float3* vox_centers,
    const float* vox_lengths,
    const float* geos,
    const float3* rgbs,

    uint32_t* tile_last,
    uint32_t* n_contrib,

    float* out_color,
    float* out_depth,
    float* out_normal,
    float* out_T,
    float* max_w)
{
    const bool track_max_w = (max_w != nullptr);

    const auto kernel_func =
        (n_samp_per_vox == 3) ?
            FwRendFunc(3) :
        (n_samp_per_vox == 2) ?
            FwRendFunc(2) :
            FwRendFunc(1) ;

    kernel_func <<<tile_grid, block>>> (
        ranges,
        vox_list,
        W, H,
        tan_fovx, tan_fovy,
        cx, cy,
        c2w_matrix,
        bg_color,
        inside_only_radius,

        bboxes,
        vox_centers,
        vox_lengths,
        geos,
        rgbs,

        tile_last,
        n_contrib,

        out_color,
        out_depth,
        out_normal,
        out_T,
        max_w);
}


// Helper function to find the next-highest bit of the MSB on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1)
    {
        step /= 2;
        if (n >> msb)
            msb += step;
        else
            msb -= step;
    }
    if (n >> msb)
        msb++;
    return msb;
}

// Duplicate each voxel by #tiles x #cam_quadrant it touches.
__global__ void duplicateWithKeys(
    int P,
    const int64_t* octree_paths,
    const uint2* bboxes,
    const uint32_t* cam_quadrant_bitsets,
    const uint32_t* n_duplicates,
    const uint32_t* n_duplicates_scan,
    uint64_t* vox_list_keys_unsorted,
    uint32_t* vox_list_unsorted,
    dim3 grid)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P || n_duplicates[idx] == 0)
        return;

    // Find this voxel's array offset in buffer for writing the key/value.
    uint32_t off = (idx == 0) ? 0 : n_duplicates_scan[idx - 1];
    uint2 tile_min, tile_max;
    getBboxTileRect(bboxes[idx], tile_min, tile_max, grid);

    // For each tile that the bounding rect overlaps, emit a key/value pair.
    // The key bit structure is [  tile ID  |  order_rank  ],
    // so the voxels are first sorted by tile and then by order_ranks.
    // The value bit structure is [  quadrant ID  |  voxel ID  ].
    const uint64_t octree_path = octree_paths[idx];
    uint32_t quadrant_bitsets = cam_quadrant_bitsets[idx];
    for (int quadrant_id = 0; quadrant_id < 8; quadrant_id++)
    {
        if ((quadrant_bitsets & (1 << quadrant_id)) == 0)
            continue;

        // Compute order_rank for the voxel in this quadrant.
        uint64_t order_rank = compute_order_rank(octree_path, quadrant_id);

        // Duplicate result to touched tiles.
        for (int y = tile_min.y; y <= tile_max.y; y++)
        {
            for (int x = tile_min.x; x <= tile_max.x; x++)
            {
                uint64_t tile_id = y * grid.x + x;
                vox_list_keys_unsorted[off] = encode_order_key(tile_id, order_rank);
                vox_list_unsorted[off] = encode_order_val(idx, quadrant_id);
                off++;
            }
        }
    }

    if (off != n_duplicates_scan[idx])
    {
        // TODO: remove sanity check.
        printf("Number of duplication mismatch !???");
        __trap();
    }
}

// The sorted vox_list_keys is now as:
//   [--sorted voxels for tile 1--  --sorted voxels for tile 2--  ...]
// We want to identify the start/end index of each tile from this list.
__global__ void identifyTileRanges(int L, uint64_t* vox_list_keys, uint2* ranges)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= L)
        return;

    // Read tile ID from key. Update start/end of tile range if at limit.
    uint64_t key = vox_list_keys[idx];
    uint32_t currtile = key >> NUM_BIT_ORDER_RANK;
    if (idx == 0)
        ranges[currtile].x = 0;
    else
    {
        uint32_t prevtile = vox_list_keys[idx - 1] >> NUM_BIT_ORDER_RANK;
        if (currtile != prevtile)
        {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1)
        ranges[currtile].y = L;
}

// Mid-level C interface for the entire rasterization procedure.
int rasterize_voxels_procedure(
    char* geom_buffer,
    std::function<char* (size_t)> binningBuffer,
    std::function<char* (size_t)> imageBuffer,
    const int P,
    const int n_samp_per_vox,
    const int width, const int height,
    const float tan_fovx, const float tan_fovy,
    const float cx, float cy,
    const float* w2c_matrix,
    const float* c2w_matrix,
    const float bg_color,
    const float inside_only_radius,
    const bool need_depth,
    const bool need_distortion,
    const bool need_normal,

    const int64_t* octree_paths,
    const float* vox_centers,
    const float* vox_lengths,
    const float* geos,
    const float* rgbs,

    float* out_color,
    float* out_depth,
    float* out_normal,
    float* out_T,
    float* max_w,

    bool debug)
{
    dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    // Recover the preprocessing results.
    RASTER_STATE::GeometryState geomState = RASTER_STATE::GeometryState::fromChunk(geom_buffer, P);

    // Dynamically resize image-based auxiliary buffers during training.
    size_t img_chunk_size = RASTER_STATE::required<RASTER_STATE::ImageState>(width * height, tile_grid.x * tile_grid.y);
    char* img_chunkptr = imageBuffer(img_chunk_size);
    RASTER_STATE::ImageState imgState = RASTER_STATE::ImageState::fromChunk(img_chunkptr, width * height, tile_grid.x * tile_grid.y);

    // Compute prefix sum over full list of the number of voxel duplications.
    cub::DeviceScan::InclusiveSum(
        geomState.scanning_temp_space,
        geomState.scan_size,
        geomState.n_duplicates,
        geomState.n_duplicates_scan,
        P);
    CHECK_CUDA(debug);

    // Retrieve total number of voxels after duplication.
    int num_rendered;
    cudaMemcpy(
        &num_rendered,
        geomState.n_duplicates_scan + P - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost);
    CHECK_CUDA(debug);

    size_t binning_chunk_size = RASTER_STATE::required<RASTER_STATE::BinningState>(num_rendered);
    char* binning_chunkptr = binningBuffer(binning_chunk_size);
    RASTER_STATE::BinningState binningState = RASTER_STATE::BinningState::fromChunk(binning_chunkptr, num_rendered);

    // For each voxel to be rendered, produce adequate [ tile ID | rank ] key
    // and the corresponding dublicated voxel [ quadrant ID | voxel ID ] to be sorted.
    duplicateWithKeys <<<(P + 255) / 256, 256>>> (
        P,
        octree_paths,
        geomState.bboxes,
        geomState.cam_quadrant_bitsets,
        geomState.n_duplicates,
        geomState.n_duplicates_scan,
        binningState.vox_list_keys_unsorted,
        binningState.vox_list_unsorted,
        tile_grid);
    CHECK_CUDA(debug);

    int bit = getHigherMsb(tile_grid.x * tile_grid.y);

    // Sort complete list of (duplicated) ID by keys.
    cub::DeviceRadixSort::SortPairs(
        binningState.list_sorting_space,
        binningState.sorting_size,
        binningState.vox_list_keys_unsorted, binningState.vox_list_keys,
        binningState.vox_list_unsorted, binningState.vox_list,
        num_rendered, 0, NUM_BIT_ORDER_RANK + bit);
    CHECK_CUDA(debug);

    cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2));
    CHECK_CUDA(debug);

    // Identify start and end of per-tile workloads in sorted list.
    if (num_rendered > 0)
    {
        identifyTileRanges <<<(num_rendered + 255) / 256, 256>>> (
            num_rendered,
            binningState.vox_list_keys,
            imgState.ranges);
        CHECK_CUDA(debug);
    }

    // Let each tile blend its range of voxels independently in parallel.
    render(
        tile_grid, block,
        imgState.ranges,
        binningState.vox_list,
        n_samp_per_vox,
        width, height,
        tan_fovx, tan_fovy,
        cx, cy,
        c2w_matrix,
        bg_color,
        inside_only_radius,
        need_depth,
        need_distortion,
        need_normal,

        geomState.bboxes,
        (float3*)vox_centers,
        vox_lengths,
        geos,
        (float3*)rgbs,

        imgState.tile_last,
        imgState.n_contrib,

        out_color,
        out_depth,
        out_normal,
        out_T,
        max_w);
    CHECK_CUDA(debug);

    return num_rendered;
}

// Mid-level C interface for per-pixel ray Lipschitz accumulation.
int rasterize_ray_lipschitz_maps_procedure(
    char* geom_buffer,
    std::function<char* (size_t)> binningBuffer,
    std::function<char* (size_t)> imageBuffer,
    const int P,
    const int n_samp_per_vox,
    const int width, const int height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* c2w_matrix,
    const float inside_only_radius,

    const int64_t* octree_paths,
    const float* vox_centers,
    const float* vox_lengths,
    const float* geos,

    float* out_ray_lipschitz_sum,
    float* out_ray_lmax,
    int* out_ray_hit_count,

    bool debug)
{
    dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    RASTER_STATE::GeometryState geomState = RASTER_STATE::GeometryState::fromChunk(geom_buffer, P);

    size_t img_chunk_size = RASTER_STATE::required<RASTER_STATE::ImageState>(width * height, tile_grid.x * tile_grid.y);
    char* img_chunkptr = imageBuffer(img_chunk_size);
    RASTER_STATE::ImageState imgState = RASTER_STATE::ImageState::fromChunk(img_chunkptr, width * height, tile_grid.x * tile_grid.y);

    cub::DeviceScan::InclusiveSum(
        geomState.scanning_temp_space,
        geomState.scan_size,
        geomState.n_duplicates,
        geomState.n_duplicates_scan,
        P);
    CHECK_CUDA(debug);

    int num_rendered;
    cudaMemcpy(
        &num_rendered,
        geomState.n_duplicates_scan + P - 1,
        sizeof(int),
        cudaMemcpyDeviceToHost);
    CHECK_CUDA(debug);
    if (num_rendered <= 0)
        return 0;

    size_t binning_chunk_size = RASTER_STATE::required<RASTER_STATE::BinningState>(num_rendered);
    char* binning_chunkptr = binningBuffer(binning_chunk_size);
    RASTER_STATE::BinningState binningState = RASTER_STATE::BinningState::fromChunk(binning_chunkptr, num_rendered);

    duplicateWithKeys <<<(P + 255) / 256, 256>>> (
        P,
        octree_paths,
        geomState.bboxes,
        geomState.cam_quadrant_bitsets,
        geomState.n_duplicates,
        geomState.n_duplicates_scan,
        binningState.vox_list_keys_unsorted,
        binningState.vox_list_unsorted,
        tile_grid);
    CHECK_CUDA(debug);

    int bit = getHigherMsb(tile_grid.x * tile_grid.y);
    cub::DeviceRadixSort::SortPairs(
        binningState.list_sorting_space,
        binningState.sorting_size,
        binningState.vox_list_keys_unsorted, binningState.vox_list_keys,
        binningState.vox_list_unsorted, binningState.vox_list,
        num_rendered, 0, NUM_BIT_ORDER_RANK + bit);
    CHECK_CUDA(debug);

    cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2));
    CHECK_CUDA(debug);
    identifyTileRanges <<<(num_rendered + 255) / 256, 256>>> (
        num_rendered,
        binningState.vox_list_keys,
        imgState.ranges);
    CHECK_CUDA(debug);

    rayLipschitzCUDA <<<tile_grid, block>>> (
        imgState.ranges,
        binningState.vox_list,
        width, height,
        n_samp_per_vox,
        tan_fovx, tan_fovy,
        cx, cy,
        c2w_matrix,
        inside_only_radius,

        geomState.bboxes,
        (float3*)vox_centers,
        vox_lengths,
        geos,

        out_ray_lipschitz_sum,
        out_ray_lmax,
        out_ray_hit_count);
    CHECK_CUDA(debug);

    return num_rendered;
}


#include "alpha_center_grad_api.cuh"

// Interface for python to run forward rasterization.
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_voxels(
    const int n_samp_per_vox,
    const int image_width, const int image_height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const torch::Tensor& w2c_matrix,
    const torch::Tensor& c2w_matrix,
    const float bg_color,
    const bool need_depth,
    const bool need_distortion,
    const bool need_normal,
    const bool track_max_w,
    const float inside_only_radius,

    const torch::Tensor& octree_paths,
    const torch::Tensor& vox_centers,
    const torch::Tensor& vox_lengths,
    const torch::Tensor& geos,
    const torch::Tensor& rgbs,

    const torch::Tensor& geomBuffer,

    const bool debug)
{
    if (vox_centers.ndimension() != 2 || vox_centers.size(1) != 3)
        AT_ERROR("vox_centers must have dimensions (num_points, 3)");
    if (rgbs.ndimension() != 2 || rgbs.size(1) != 3)
        AT_ERROR("rgbs should be either (num_points, 3)");
    if (vox_centers.size(0) != rgbs.size(0))
        AT_ERROR("size mismatch");

    const int P = vox_centers.size(0);
    const int H = image_height;
    const int W = image_width;

    auto float_opts = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    auto byte_opts = torch::TensorOptions(torch::kByte).device(torch::kCUDA);

    torch::Tensor out_color = torch::full({3, H, W}, 0.f, float_opts);
    torch::Tensor out_depth = need_depth || need_distortion ? torch::full({3, H, W}, 0.f, float_opts) : torch::empty({0});
    torch::Tensor out_normal = need_normal ? torch::full({3, H, W}, 0.f, float_opts) : torch::empty({0});
    torch::Tensor out_T = torch::full({1, H, W}, 0.f, float_opts);
    torch::Tensor max_w = track_max_w ? torch::full({P, 1}, 0.f, float_opts) : torch::empty({0});

    torch::Tensor binningBuffer = torch::empty({0}, byte_opts);
    torch::Tensor imgBuffer = torch::empty({0}, byte_opts);
    std::function<char*(size_t)> binningFunc = RASTER_STATE::resizeFunctional(binningBuffer);
    std::function<char*(size_t)> imgFunc = RASTER_STATE::resizeFunctional(imgBuffer);

    float* max_w_pointer = nullptr;
    if (track_max_w)
        max_w_pointer = max_w.contiguous().data_ptr<float>();

    int rendered = 0;
    if(P != 0)
        rendered = rasterize_voxels_procedure(
            reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
            binningFunc,
            imgFunc,
            P,
            n_samp_per_vox,

            W, H,
            tan_fovx, tan_fovy,
            cx, cy,
            w2c_matrix.contiguous().data_ptr<float>(),
            c2w_matrix.contiguous().data_ptr<float>(),
            bg_color,
            inside_only_radius,
            need_depth,
            need_distortion,
            need_normal,

            octree_paths.contiguous().data_ptr<int64_t>(),
            vox_centers.contiguous().data_ptr<float>(),
            vox_lengths.contiguous().data_ptr<float>(),
            geos.contiguous().data_ptr<float>(),
            rgbs.contiguous().data_ptr<float>(),

            out_color.contiguous().data_ptr<float>(),
            out_depth.contiguous().data_ptr<float>(),
            out_normal.contiguous().data_ptr<float>(),
            out_T.contiguous().data_ptr<float>(),
            max_w_pointer,

            debug);

    return std::make_tuple(rendered, binningBuffer, imgBuffer, out_color, out_depth, out_normal, out_T, max_w);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_ray_lipschitz_maps(
    const int n_samp_per_vox,
    const int image_width, const int image_height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const torch::Tensor& w2c_matrix,
    const torch::Tensor& c2w_matrix,
    const float near,
    const float inside_only_radius,

    const torch::Tensor& octree_paths,
    const torch::Tensor& vox_centers,
    const torch::Tensor& vox_lengths,
    const torch::Tensor& geos,

    const bool debug)
{
    if (n_samp_per_vox < 1)
        AT_ERROR("n_samp_per_vox must be positive");
    if (vox_centers.ndimension() != 2 || vox_centers.size(1) != 3)
        AT_ERROR("vox_centers must have dimensions (num_points, 3)");
    if (vox_lengths.numel() != vox_centers.size(0))
        AT_ERROR("vox_lengths size mismatch");
    if (geos.ndimension() != 2 || geos.size(0) != vox_centers.size(0) || geos.size(1) != 8)
        AT_ERROR("geos must have dimensions (num_points, 8)");

    const int P = vox_centers.size(0);
    const int H = image_height;
    const int W = image_width;

    auto float_opts = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    auto int_opts = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    auto byte_opts = torch::TensorOptions(torch::kByte).device(torch::kCUDA);

    torch::Tensor ray_lipschitz_sum = torch::full({H, W}, 0.f, float_opts);
    torch::Tensor ray_lmax = torch::full({H, W}, 0.f, float_opts);
    torch::Tensor ray_hit_count = torch::full({H, W}, 0, int_opts);

    if (P == 0)
        return std::make_tuple(ray_lipschitz_sum, ray_lmax, ray_hit_count);

    auto preprocess_pkg = PREPROCESS::rasterize_preprocess(
        image_width,
        image_height,
        tan_fovx,
        tan_fovy,
        cx,
        cy,
        w2c_matrix,
        c2w_matrix,
        near,
        inside_only_radius,
        octree_paths,
        vox_centers,
        vox_lengths,
        debug);
    torch::Tensor geomBuffer = std::get<1>(preprocess_pkg);

    torch::Tensor binningBuffer = torch::empty({0}, byte_opts);
    torch::Tensor imgBuffer = torch::empty({0}, byte_opts);
    std::function<char*(size_t)> binningFunc = RASTER_STATE::resizeFunctional(binningBuffer);
    std::function<char*(size_t)> imgFunc = RASTER_STATE::resizeFunctional(imgBuffer);

    rasterize_ray_lipschitz_maps_procedure(
        reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
        binningFunc,
        imgFunc,
        P,
        n_samp_per_vox,
        W, H,
        tan_fovx, tan_fovy,
        cx, cy,
        c2w_matrix.contiguous().data_ptr<float>(),
        inside_only_radius,
        octree_paths.contiguous().data_ptr<int64_t>(),
        vox_centers.contiguous().data_ptr<float>(),
        vox_lengths.contiguous().data_ptr<float>(),
        geos.contiguous().data_ptr<float>(),
        ray_lipschitz_sum.contiguous().data_ptr<float>(),
        ray_lmax.contiguous().data_ptr<float>(),
        ray_hit_count.contiguous().data_ptr<int>(),
        debug);

    return std::make_tuple(ray_lipschitz_sum, ray_lmax, ray_hit_count);
}

std::tuple<torch::Tensor, torch::Tensor>
rasterize_angular_tau_error_map(
    const int image_width, const int image_height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const torch::Tensor& c2w_matrix,
    const float inside_only_radius,
    const int angular_radial_bins,
    const float angular_delta,

    const torch::Tensor& voxel_centers,
    const torch::Tensor& voxel_lipschitz,
    const float voxel_half_diag,

    const int method,
    const bool debug)
{
    if (voxel_centers.ndimension() != 2 || voxel_centers.size(1) != 3)
        AT_ERROR("voxel_centers must have dimensions (num_points, 3)");
    if (voxel_lipschitz.numel() != voxel_centers.size(0))
        AT_ERROR("voxel_lipschitz size mismatch");
    if (method < 0 || method > 2)
        AT_ERROR("method must be 0 (auto), 1 (gather), or 2 (scatter)");
    if (!voxel_centers.is_cuda() || !voxel_lipschitz.is_cuda() || !c2w_matrix.is_cuda())
        AT_ERROR("angular tau inputs must be CUDA tensors");
    if (voxel_centers.scalar_type() != torch::kFloat32 ||
            voxel_lipschitz.scalar_type() != torch::kFloat32 ||
            c2w_matrix.scalar_type() != torch::kFloat32)
        AT_ERROR("angular tau inputs must be float32 tensors");

    const int P = voxel_centers.size(0);
    const int H = image_height;
    const int W = image_width;

    auto float_opts = voxel_centers.options().dtype(torch::kFloat32);
    auto int_opts = torch::TensorOptions(torch::kInt32).device(voxel_centers.device());
    torch::Tensor tau_error = torch::full({H, W}, 0.f, float_opts);
    torch::Tensor hit_count = torch::full({H, W}, 0, int_opts);

    if (P == 0 || inside_only_radius <= 0.f)
        return std::make_tuple(tau_error, hit_count);

    // Scatter needs a spherical camera (its cone footprint math assumes the
    // equirectangular mapping) and one float+int per pixel and radial bin.
    const int bins = max(angular_radial_bins, 1);
    const bool spherical = (tan_fovx < 0.f) || (tan_fovy < 0.f);
    const int64_t scatter_entries = (int64_t)W * H * bins;
    const bool scatter_ok = spherical && scatter_entries <= ANGULAR_SCATTER_MAX_ENTRIES;
    if (method == 2 && !scatter_ok)
        AT_ERROR("scatter angular tau requires a spherical camera and "
                 "W*H*bins <= ", ANGULAR_SCATTER_MAX_ENTRIES);
    if (scatter_ok && method != 1)
    {
        torch::Tensor bin_G = torch::zeros({scatter_entries}, float_opts);
        torch::Tensor bin_hits = torch::zeros({scatter_entries}, int_opts);
        angularTauScatterCUDA <<<P, ANGULAR_SCATTER_THREADS>>> (
            W, H,
            tan_fovx, tan_fovy,
            cx, cy,
            c2w_matrix.contiguous().data_ptr<float>(),
            inside_only_radius,
            angular_radial_bins,
            angular_delta,
            P,
            (float3*)voxel_centers.contiguous().data_ptr<float>(),
            voxel_lipschitz.contiguous().data_ptr<float>(),
            voxel_half_diag,
            bin_G.data_ptr<float>(),
            bin_hits.data_ptr<int>());
        CHECK_CUDA(debug);
        angularTauFinalizeCUDA <<<(W * H + 255) / 256, 256>>> (
            W, H,
            inside_only_radius,
            angular_radial_bins,
            angular_delta,
            bin_G.data_ptr<float>(),
            bin_hits.data_ptr<int>(),
            tau_error.data_ptr<float>(),
            hit_count.data_ptr<int>());
        CHECK_CUDA(debug);
        return std::make_tuple(tau_error, hit_count);
    }

    const bool use_optimized_kernel =
        bins <= ANGULAR_TAU_OPT_MAX_RADIAL_BINS;
    if (use_optimized_kernel)
        angularTauErrorCUDA <<<(W * H), ANGULAR_TAU_THREADS>>> (
            W, H,
            tan_fovx, tan_fovy,
            cx, cy,
            c2w_matrix.contiguous().data_ptr<float>(),
            inside_only_radius,
            angular_radial_bins,
            angular_delta,
            P,
            (float3*)voxel_centers.contiguous().data_ptr<float>(),
            voxel_lipschitz.contiguous().data_ptr<float>(),
            voxel_half_diag,
            tau_error.contiguous().data_ptr<float>(),
            hit_count.contiguous().data_ptr<int>());
    else
        angularTauErrorLegacyCUDA <<<(W * H), ANGULAR_TAU_THREADS>>> (
            W, H,
            tan_fovx, tan_fovy,
            cx, cy,
            c2w_matrix.contiguous().data_ptr<float>(),
            inside_only_radius,
            angular_radial_bins,
            angular_delta,
            P,
            (float3*)voxel_centers.contiguous().data_ptr<float>(),
            voxel_lipschitz.contiguous().data_ptr<float>(),
            voxel_half_diag,
            tau_error.contiguous().data_ptr<float>(),
            hit_count.contiguous().data_ptr<int>());
    CHECK_CUDA(debug);

    return std::make_tuple(tau_error, hit_count);
}

torch::Tensor bound_alpha_upper_max(
    const torch::Tensor& rendered_alpha,
    const torch::Tensor& tau_error_map,
    const bool debug)
{
    if (!rendered_alpha.is_cuda() || !tau_error_map.is_cuda())
        AT_ERROR("bound alpha inputs must be CUDA tensors");
    if (rendered_alpha.scalar_type() != torch::kFloat32 ||
            tau_error_map.scalar_type() != torch::kFloat32)
        AT_ERROR("bound alpha inputs must be float32 tensors");
    if (rendered_alpha.numel() != tau_error_map.numel())
        AT_ERROR("rendered_alpha and tau_error_map must have the same number of elements");

    const int N = tau_error_map.numel();
    auto float_opts = tau_error_map.options().dtype(torch::kFloat32);
    torch::Tensor out_max = torch::full({1}, 0.f, float_opts);
    if (N == 0)
        return out_max;

    const int blocks = min(1024, (N + BOUND_ALPHA_THREADS - 1) / BOUND_ALPHA_THREADS);
    torch::Tensor partial_max = torch::empty({blocks}, float_opts);
    torch::Tensor rendered_alpha_contig = rendered_alpha.contiguous();
    torch::Tensor tau_error_map_contig = tau_error_map.contiguous();

    boundAlphaUpperPartialCUDA <<<blocks, BOUND_ALPHA_THREADS>>> (
        rendered_alpha_contig.data_ptr<float>(),
        tau_error_map_contig.data_ptr<float>(),
        N,
        partial_max.data_ptr<float>());
    CHECK_CUDA(debug);

    size_t reduce_temp_bytes = 0;
    cub::DeviceReduce::Max(
        nullptr,
        reduce_temp_bytes,
        partial_max.data_ptr<float>(),
        out_max.data_ptr<float>(),
        blocks);
    auto byte_opts = torch::TensorOptions(torch::kByte).device(tau_error_map.device());
    torch::Tensor reduce_temp = torch::empty({static_cast<long>(reduce_temp_bytes)}, byte_opts);
    cub::DeviceReduce::Max(
        reduce_temp.contiguous().data_ptr(),
        reduce_temp_bytes,
        partial_max.data_ptr<float>(),
        out_max.data_ptr<float>(),
        blocks);
    CHECK_CUDA(debug);

    return out_max;
}

}
