#pragma once

// The fork's GGUF-blocks MoE expert Op, kept beside upstream's: upstream specialises
// moe_experts_gguf to Edge0's 2560 hidden; these artifacts carry their own width per expert.
#include "ninfer/ops/moe_experts.h"

namespace ninfer::ops {

[[nodiscard]] std::size_t moe_experts_blocks_workspace_bytes(std::int32_t tokens);
void moe_experts_blocks(const Tensor& m, const Tensor& ids, const Tensor& weights, const Tensor& shared, const GgufMoeWeights& banks, WorkspaceArena& workspace, Tensor& y, cudaStream_t stream);
[[nodiscard]] GgufMoeStage moe_experts_blocks_begin(const Tensor& m, WorkspaceArena& workspace, cudaStream_t stream);
void moe_experts_blocks_add(const GgufMoeStage& stage, const Tensor& m, const Tensor& ids, const Tensor& weights, const Tensor* shared, const GgufMoeWeights& banks, WorkspaceArena& workspace, cudaStream_t stream);
void moe_experts_blocks_add_products(const GgufMoeStage& stage, const float* values, const std::int32_t* pairs, const std::int32_t* count, std::int32_t max_count, const Tensor& weights, cudaStream_t stream);
void moe_experts_blocks_finish(const GgufMoeStage& stage, Tensor& y, cudaStream_t stream);
[[nodiscard]] bool moe_experts_blocks_decode_supported(const GgufMoeWeights& banks, std::int32_t tokens);
[[nodiscard]] std::size_t moe_experts_blocks_decode_workspace_bytes(std::int32_t tokens);
[[nodiscard]] GgufMoeDecode moe_experts_blocks_decode_begin(const Tensor& m, const Tensor& ids, const Tensor& shared, const GgufMoeWeights& banks, WorkspaceArena& workspace, cudaStream_t stream, const GgufMoeSide* side = nullptr);
void moe_experts_blocks_decode_missing(const GgufMoeDecode& state, const Tensor& m, const Tensor& ids, const GgufMoeWeights& banks, cudaStream_t stream);
void moe_experts_blocks_decode_finish(const GgufMoeDecode& state, const Tensor& ids, const Tensor* missing_ids, const Tensor& weights, const GgufMoeWeights& banks, const GgufMoeWeights* missing_banks, const float* products, const std::int32_t* product_pairs, const std::int32_t* product_count, Tensor& y, cudaStream_t stream);

} // namespace ninfer::ops
