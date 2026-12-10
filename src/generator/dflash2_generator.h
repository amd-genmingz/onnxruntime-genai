// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "decoding/speculative_stats.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace Generators {

struct Config;

// Single-request, greedy generator for a contiguous-KV DFlash2 model described
// by model.decoder, model.embedding and model.dflash2.contiguous. The paged
// Engine drafter uses a different graph contract. A confidence threshold
// overrides model.dflash2.contiguous.confidence_threshold.
struct DFlash2Generator {
  DFlash2Generator(const Config& config, size_t max_length,
                   std::optional<float> confidence_threshold = std::nullopt);
  ~DFlash2Generator();

  // Selects model.dflash2.num_draft_tokens.
  static constexpr size_t kAllDraftTokens = static_cast<size_t>(-1);

  void Reset(size_t max_draft_tokens = kAllDraftTokens);
  void AppendTokens(std::span<const int32_t> input_ids);
  void GenerateNextToken();
  bool IsDone() const;
  std::span<const int32_t> GetSequence() const;
  SpeculativeStats GetSpeculativeStats() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace Generators
