/*
 * Spherical opacity Jacobian with respect to camera center.
 * Included from forward.cu inside namespace FORWARD.
 */

__forceinline__ __device__ float2 ray_aabb_origin_grad(
    const float3 vox_c, const float vox_l, const float3 ro, const float3 rd_inv,
    float3& da_dro, float3& db_dro)
{
    const float vox_r = 0.5f * vox_l;
    const float3 dir = vox_c - ro;
    const float3 t0 = (dir - vox_r) * rd_inv;
    const float3 t1 = (dir + vox_r) * rd_inv;
    const float near_vals[3] = {min(t0.x, t1.x), min(t0.y, t1.y), min(t0.z, t1.z)};
    const float far_vals[3] = {max(t0.x, t1.x), max(t0.y, t1.y), max(t0.z, t1.z)};
    const float inv_vals[3] = {rd_inv.x, rd_inv.y, rd_inv.z};
    int near_axis = 0, far_axis = 0;
    if (near_vals[1] > near_vals[near_axis]) near_axis = 1;
    if (near_vals[2] > near_vals[near_axis]) near_axis = 2;
    if (far_vals[1] < far_vals[far_axis]) far_axis = 1;
    if (far_vals[2] < far_vals[far_axis]) far_axis = 2;
    da_dro = make_float3(0.f, 0.f, 0.f);
    db_dro = make_float3(0.f, 0.f, 0.f);
    if (near_axis == 0) da_dro.x = -inv_vals[near_axis];
    if (near_axis == 1) da_dro.y = -inv_vals[near_axis];
    if (near_axis == 2) da_dro.z = -inv_vals[near_axis];
    if (far_axis == 0) db_dro.x = -inv_vals[far_axis];
    if (far_axis == 1) db_dro.y = -inv_vals[far_axis];
    if (far_axis == 2) db_dro.z = -inv_vals[far_axis];
    return make_float2(near_vals[near_axis], far_vals[far_axis]);
}

__forceinline__ __device__ float trilinear_value_gradient(
    const float* __restrict__ geo, const float3 q, float3& grad_q)
{
    const float wx[2] = {1.f - q.x, q.x};
    const float wy[2] = {1.f - q.y, q.y};
    const float wz[2] = {1.f - q.z, q.z};
    float value = 0.f;
    grad_q = make_float3(0.f, 0.f, 0.f);
    for (int y = 0; y < 2; ++y) for (int z = 0; z < 2; ++z) {
        const int i0 = (y << 1) | z;
        grad_q.x += (geo[4 | i0] - geo[i0]) * wy[y] * wz[z];
    }
    for (int x = 0; x < 2; ++x) for (int z = 0; z < 2; ++z) {
        const int i0 = (x << 2) | z;
        grad_q.y += (geo[i0 | 2] - geo[i0]) * wx[x] * wz[z];
    }
    for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) {
        const int i0 = (x << 2) | (y << 1);
        grad_q.z += (geo[i0 | 1] - geo[i0]) * wx[x] * wy[y];
    }
    for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y)
        for (int z = 0; z < 2; ++z)
            value += geo[(x << 2) | (y << 1) | z] * wx[x] * wy[y] * wz[z];
    return value;
}

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
sphericalAlphaCenterGradCUDA(
    const uint2* __restrict__ ranges, const uint32_t* __restrict__ vox_list,
    int W, int H, const int n_samp_per_vox,
    const float tan_fovx, const float tan_fovy, const float cx, const float cy,
    const float* __restrict__ c2w_matrix, const float inside_only_radius,
    const uint2* __restrict__ bboxes, const float3* __restrict__ vox_centers,
    const float* __restrict__ vox_lengths, const float* __restrict__ geos,
    float* __restrict__ out_alpha, float3* __restrict__ out_dalpha_dcenter)
{
    auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const int thread_id = block.thread_rank();
    const int tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    const uint2 pix_min = {block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y};
    uint2 pix;
    uint32_t pix_id;
    float2 pixf;
    if (BLOCK_X % 8 == 0 && BLOCK_Y % 4 == 0) {
        const int macro_x_num = BLOCK_X / 8;
        const int macro_id = thread_id / 32;
        const int micro_id = thread_id % 32;
        pix = {pix_min.x + (macro_id % macro_x_num) * 8 + micro_id % 8,
               pix_min.y + (macro_id / macro_x_num) * 4 + micro_id / 8};
        pix_id = W * pix.y + pix.x;
        pixf = {(float)pix.x, (float)pix.y};
    } else {
        pix = {pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y};
        pix_id = W * pix.y + pix.x;
        pixf = {(float)pix.x, (float)pix.y};
    }

    const bool inside = (pix.x < W) && (pix.y < H);
    bool done = !inside;
    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd = rotate_3x4(c2w_matrix, cam_rd) * (1.f / rd_norm);
    const float3 rd_inv = make_float3(1.f / rd.x, 1.f / rd.y, 1.f / rd.z);
    const float3 ro = last_col_3x4(c2w_matrix);
    const uint32_t pix_quad_id = compute_ray_quadrant_id(rd);
    const uint2 range = ranges[tile_id];
    const int rounds = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int to_do = range.y - range.x;

    __shared__ int collected_quad_id[BLOCK_SIZE];
    __shared__ uint2 collected_bbox[BLOCK_SIZE];
    __shared__ float3 collected_vox_c[BLOCK_SIZE];
    __shared__ float collected_vox_l[BLOCK_SIZE];
    __shared__ float collected_geo[BLOCK_SIZE * 8];

    float T = 1.f;
    float3 dT = make_float3(0.f, 0.f, 0.f);
    for (int round = 0; round < rounds; ++round, to_do -= BLOCK_SIZE) {
        const int progress = round * BLOCK_SIZE + thread_id;
        if (range.x + progress < range.y) {
            const uint32_t order_val = vox_list[range.x + progress];
            const uint32_t vox_id = decode_order_val_4_vox_id(order_val);
            collected_quad_id[thread_id] = decode_order_val_4_quadrant_id(order_val);
            collected_bbox[thread_id] = bboxes[vox_id];
            collected_vox_c[thread_id] = vox_centers[vox_id];
            collected_vox_l[thread_id] = vox_lengths[vox_id];
            for (int k = 0; k < 8; ++k)
                collected_geo[thread_id * 8 + k] = geos[vox_id * 8 + k];
        }
        block.sync();

        const int end_j = min(BLOCK_SIZE, to_do);
        for (int j = 0; !done && j < end_j; ++j) {
            if (!pix_in_bbox(pix, collected_bbox[j]) ||
                pix_quad_id != collected_quad_id[j]) continue;
            float3 da, db;
            const float2 ab = ray_aabb_origin_grad(
                collected_vox_c[j], collected_vox_l[j], ro, rd_inv, da, db);
            float a = ab.x, b = ab.y;
            if (inside_only_radius > 0.f) {
                if (a < 0.f) { a = 0.f; da = make_float3(0.f, 0.f, 0.f); }
                if (b > inside_only_radius) {
                    b = inside_only_radius;
                    db = make_float3(0.f, 0.f, 0.f);
                }
            }
            if (!(a <= b) || !isfinite(a) || !isfinite(b)) continue;

            const float vox_l = collected_vox_l[j];
            const float inv_vox_l = 1.f / vox_l;
            const float step_size = (b - a) / (float)n_samp_per_vox;
            const float3 dstep = (db - da) * (1.f / (float)n_samp_per_vox);
            float vol_int = 0.f;
            float3 dvol = make_float3(0.f, 0.f, 0.f);
            for (int k = 0; k < n_samp_per_vox; ++k) {
                const float u = ((float)k + 0.5f) / (float)n_samp_per_vox;
                const float t = (1.f - u) * a + u * b;
                const float3 dt = (1.f - u) * da + u * db;
                const float3 q = (ro + t * rd -
                    (collected_vox_c[j] - 0.5f * vox_l)) * inv_vox_l;
                float3 grad_q;
                const float density_param = trilinear_value_gradient(
                    collected_geo + j * 8, q, grad_q);
                const float sigma = exp_linear_11(density_param);
                const float sigma_grad = exp_linear_11_bw(density_param);
                const float3 grad_world = grad_q * inv_vox_l;
                const float3 ddensity = grad_world + dot(grad_world, rd) * dt;
                vol_int += STEP_SZ_SCALE * step_size * sigma;
                dvol = dvol + STEP_SZ_SCALE * (
                    sigma * dstep + step_size * sigma_grad * ddensity);
            }
            float alpha = 1.f - expf(-vol_int);
            float3 dalpha = expf(-vol_int) * dvol;
            if (alpha > MAX_ALPHA) {
                alpha = MAX_ALPHA;
                dalpha = make_float3(0.f, 0.f, 0.f);
            }
            if (alpha < MIN_ALPHA) continue;
            dT = (1.f - alpha) * dT - T * dalpha;
            T *= (1.f - alpha);
            done |= (T < EARLY_STOP_T);
        }
        block.sync();
    }
    if (inside) {
        out_alpha[pix_id] = 1.f - T;
        out_dalpha_dcenter[pix_id] = -dT;
    }
}
