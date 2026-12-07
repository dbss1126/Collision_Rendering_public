/*
 * Host launch and PyTorch interface for spherical alpha camera-center Jacobians.
 * Included from forward.cu inside namespace FORWARD.
 */

int rasterize_spherical_alpha_center_grad_procedure(
    char* geom_buffer,
    std::function<char* (size_t)> binningBuffer,
    std::function<char* (size_t)> imageBuffer,
    const int P, const int n_samp_per_vox,
    const int width, const int height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* c2w_matrix, const float inside_only_radius,
    const int64_t* octree_paths, const float* vox_centers,
    const float* vox_lengths, const float* geos,
    float* out_alpha, float* out_dalpha_dcenter, bool debug)
{
    dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X,
                   (height + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    RASTER_STATE::GeometryState geomState =
        RASTER_STATE::GeometryState::fromChunk(geom_buffer, P);
    const size_t img_chunk_size =
        RASTER_STATE::required<RASTER_STATE::ImageState>(
            width * height, tile_grid.x * tile_grid.y);
    char* img_chunkptr = imageBuffer(img_chunk_size);
    RASTER_STATE::ImageState imgState =
        RASTER_STATE::ImageState::fromChunk(
            img_chunkptr, width * height, tile_grid.x * tile_grid.y);

    cub::DeviceScan::InclusiveSum(
        geomState.scanning_temp_space, geomState.scan_size,
        geomState.n_duplicates, geomState.n_duplicates_scan, P);
    CHECK_CUDA(debug);

    int num_rendered;
    cudaMemcpy(&num_rendered, geomState.n_duplicates_scan + P - 1,
               sizeof(int), cudaMemcpyDeviceToHost);
    CHECK_CUDA(debug);
    if (num_rendered <= 0) return 0;

    const size_t binning_chunk_size =
        RASTER_STATE::required<RASTER_STATE::BinningState>(num_rendered);
    char* binning_chunkptr = binningBuffer(binning_chunk_size);
    RASTER_STATE::BinningState binningState =
        RASTER_STATE::BinningState::fromChunk(binning_chunkptr, num_rendered);
    duplicateWithKeys <<<(P + 255) / 256, 256>>> (
        P, octree_paths, geomState.bboxes, geomState.cam_quadrant_bitsets,
        geomState.n_duplicates, geomState.n_duplicates_scan,
        binningState.vox_list_keys_unsorted, binningState.vox_list_unsorted,
        tile_grid);
    CHECK_CUDA(debug);

    const int bit = getHigherMsb(tile_grid.x * tile_grid.y);
    cub::DeviceRadixSort::SortPairs(
        binningState.list_sorting_space, binningState.sorting_size,
        binningState.vox_list_keys_unsorted, binningState.vox_list_keys,
        binningState.vox_list_unsorted, binningState.vox_list,
        num_rendered, 0, NUM_BIT_ORDER_RANK + bit);
    CHECK_CUDA(debug);
    cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2));
    CHECK_CUDA(debug);
    identifyTileRanges <<<(num_rendered + 255) / 256, 256>>> (
        num_rendered, binningState.vox_list_keys, imgState.ranges);
    CHECK_CUDA(debug);

    sphericalAlphaCenterGradCUDA <<<tile_grid, block>>> (
        imgState.ranges, binningState.vox_list,
        width, height, n_samp_per_vox,
        tan_fovx, tan_fovy, cx, cy, c2w_matrix, inside_only_radius,
        geomState.bboxes, (float3*)vox_centers, vox_lengths, geos,
        out_alpha, (float3*)out_dalpha_dcenter);
    CHECK_CUDA(debug);
    return num_rendered;
}

std::tuple<torch::Tensor, torch::Tensor>
rasterize_spherical_alpha_camera_center_grad(
    const int n_samp_per_vox,
    const int image_width, const int image_height,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const torch::Tensor& w2c_matrix,
    const torch::Tensor& c2w_matrix,
    const float near, const float inside_only_radius,
    const torch::Tensor& octree_paths,
    const torch::Tensor& vox_centers,
    const torch::Tensor& vox_lengths,
    const torch::Tensor& geos,
    const bool debug)
{
    if (octree_paths.scalar_type() != torch::kInt64)
        AT_ERROR("octree_paths must be int64");
    if (n_samp_per_vox < 1 || n_samp_per_vox > MAX_N_SAMP)
        AT_ERROR("n_samp_per_vox is outside the supported range");
    if (vox_centers.ndimension() != 2 || vox_centers.size(1) != 3)
        AT_ERROR("vox_centers must have dimensions (num_points, 3)");
    if (vox_lengths.numel() != vox_centers.size(0))
        AT_ERROR("vox_lengths size mismatch");
    if (geos.ndimension() != 2 || geos.size(0) != vox_centers.size(0) ||
        geos.size(1) != 8)
        AT_ERROR("geos must have dimensions (num_points, 8)");
    if (!octree_paths.is_cuda() || !vox_centers.is_cuda() ||
        !vox_lengths.is_cuda() || !geos.is_cuda() ||
        !w2c_matrix.is_cuda() || !c2w_matrix.is_cuda())
        AT_ERROR("spherical alpha camera-center gradient requires CUDA tensors");
    if (vox_centers.scalar_type() != torch::kFloat32 ||
        vox_lengths.scalar_type() != torch::kFloat32 ||
        geos.scalar_type() != torch::kFloat32 ||
        w2c_matrix.scalar_type() != torch::kFloat32 ||
        c2w_matrix.scalar_type() != torch::kFloat32)
        AT_ERROR("spherical alpha camera-center gradient requires float32 tensors");

    const int P = vox_centers.size(0);
    const int H = image_height;
    const int W = image_width;
    auto float_opts = torch::TensorOptions(torch::kFloat32).device(vox_centers.device());
    auto byte_opts = torch::TensorOptions(torch::kByte).device(vox_centers.device());
    torch::Tensor alpha = torch::zeros({1, H, W}, float_opts);
    torch::Tensor dalpha_dcenter = torch::zeros({H, W, 3}, float_opts);
    if (P == 0) return std::make_tuple(alpha, dalpha_dcenter);

    auto preprocess_pkg = PREPROCESS::rasterize_preprocess(
        W, H, tan_fovx, tan_fovy, cx, cy,
        w2c_matrix, c2w_matrix, near, inside_only_radius,
        octree_paths, vox_centers, vox_lengths, debug);
    torch::Tensor geomBuffer = std::get<1>(preprocess_pkg);
    torch::Tensor binningBuffer = torch::empty({0}, byte_opts);
    torch::Tensor imgBuffer = torch::empty({0}, byte_opts);
    std::function<char*(size_t)> binningFunc =
        RASTER_STATE::resizeFunctional(binningBuffer);
    std::function<char*(size_t)> imgFunc =
        RASTER_STATE::resizeFunctional(imgBuffer);

    rasterize_spherical_alpha_center_grad_procedure(
        reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
        binningFunc, imgFunc, P, n_samp_per_vox, W, H,
        tan_fovx, tan_fovy, cx, cy,
        c2w_matrix.contiguous().data_ptr<float>(), inside_only_radius,
        octree_paths.contiguous().data_ptr<int64_t>(),
        vox_centers.contiguous().data_ptr<float>(),
        vox_lengths.contiguous().data_ptr<float>(),
        geos.contiguous().data_ptr<float>(),
        alpha.contiguous().data_ptr<float>(),
        dalpha_dcenter.contiguous().data_ptr<float>(), debug);
    return std::make_tuple(alpha, dalpha_dcenter);
}
