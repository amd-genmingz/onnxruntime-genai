// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "dflash2_generator.h"

#include "generators.h"
#include "ep/amdgpu/interface.h"
#include "models/io/kv_cache.h"
#include "models/model.h"
#include "models/onnxruntime_api.h"
#include "models/session_options.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Generators {
namespace {

using Value = std::unique_ptr<OrtValue>;
using Shape = std::vector<int64_t>;
using Values = std::unordered_map<std::string, Value>;
using Clock = std::chrono::steady_clock;

struct Port {
  std::string name;
  Shape shape;
  ONNXTensorElementDataType type;
};

std::vector<Port> Ports(const OrtSession& session, bool inputs) {
  auto names = inputs ? session.GetInputNames() : session.GetOutputNames();
  std::vector<Port> ports;
  for (size_t i = 0; i < names.size(); ++i) {
    auto info = inputs ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
    auto& tensor = info->GetTensorTypeAndShapeInfo();
    ports.push_back({std::move(names[i]), tensor.GetShape(), tensor.GetElementType()});
  }
  return ports;
}

const Port* TryFind(const std::vector<Port>& ports, const std::string& name) {
  if (name.empty())
    return nullptr;
  auto it = std::find_if(ports.begin(), ports.end(), [&](const Port& p) { return p.name == name; });
  return it == ports.end() ? nullptr : &*it;
}

const Port& Find(const std::vector<Port>& ports, const std::string& name) {
  const auto* port = TryFind(ports, name);
  if (!port)
    throw std::invalid_argument("DFlash2Generator: missing graph port " + name);
  return *port;
}

size_t ElementSize(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      return 2;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return 8;
    default:
      throw std::invalid_argument("DFlash2Generator: unsupported tensor element type");
  }
}

std::filesystem::path ResolveFile(const Config& config, const std::string& file, const char* field) {
  if (file.empty())
    throw std::invalid_argument(std::string{"DFlash2Generator: "} + field + " is required");
  return std::filesystem::path{config.ResolvePath(file).c_str()};
}

std::unique_ptr<OrtSession> Open(OrtEnv& env, const std::filesystem::path& path, const OrtSessionOptions& options) {
  if (!std::filesystem::is_regular_file(path))
    throw std::invalid_argument("DFlash2Generator: graph not found: " + path.string());
  return OrtSession::Create(env, path.c_str(), &options);
}

// Applies the configured session options and appends the providers the same
// way Model does. Returns the device of the first device-backed provider, or
// nullptr when the providers supply none.
DeviceInterface* Configure(const Config& config, const Config::SessionOptions& source, OrtSessionOptions& options) {
  ApplySessionOptionsFromConfig(config, source, options);
  auto providers = source.providers;
  if (providers.empty()) {
    for (const auto& provider : source.provider_options)
      providers.push_back(provider.name);
  }
  if (providers.empty())
    return nullptr;
  return SetProviderSessionOptions(options, providers, source.provider_options, true, config);
}

Values Run(OrtSession& session, OrtIoBinding& binding) {
  binding.SynchronizeInputs();
  session.Run(nullptr, binding);
  binding.SynchronizeOutputs();
  auto names = binding.GetOutputNames();
  auto values = binding.GetOutputValues();
  Values outputs;
  for (size_t i = 0; i < names.size(); ++i)
    outputs.emplace(std::move(names[i]), std::move(values[i]));
  return outputs;
}

std::vector<int64_t> Positions(int64_t start, int64_t count, size_t repeats = 1) {
  std::vector<int64_t> positions(static_cast<size_t>(count) * repeats);
  for (size_t i = 0; i < repeats; ++i)
    std::iota(positions.begin() + i * count, positions.begin() + (i + 1) * count, start);
  return positions;
}

// Position inputs are either [batch, rows] or [planes, batch, rows] (mRoPE).
size_t PositionPlanes(const Port& port) {
  if (port.shape.size() == 2)
    return 0;
  if (port.shape.size() == 3 && port.shape[0] > 0)
    return static_cast<size_t>(port.shape[0]);
  throw std::invalid_argument("DFlash2Generator: unsupported position input shape for " + port.name);
}

Shape PositionShape(size_t planes, int64_t count) {
  return planes ? Shape{static_cast<int64_t>(planes), 1, count} : Shape{1, count};
}

}  // namespace

struct DFlash2Generator::State {
  State(const Config& config, size_t max_length, std::optional<float> confidence_threshold)
      : max_length_{max_length} {
    const auto& model = config.model;
    const auto& decoder = model.decoder;
    const auto& dflash2 = model.dflash2;
    const auto& contiguous = dflash2.contiguous;
    if (!contiguous.IsConfigured())
      throw std::invalid_argument("DFlash2Generator: model.dflash2.contiguous.verify_filename is required");
    if (dflash2.is_dspark)
      throw std::invalid_argument("DFlash2Generator: DSpark drafters are not supported");
    threshold_ = confidence_threshold.value_or(contiguous.confidence_threshold);
    if (!std::isfinite(threshold_) || threshold_ < 0 || threshold_ > 1)
      throw std::invalid_argument("DFlash2Generator: confidence threshold must be in [0, 1]");

    cache_slots_ = contiguous.max_cache_length;
    prefill_chunk_ = static_cast<size_t>(contiguous.prefill_chunk_size);
    block_ = dflash2.block_size;
    draft_slots_ = dflash2.num_draft_tokens;
    vocab_ = model.vocab_size;
    eos_.assign(model.eos_token_id.begin(), model.eos_token_id.end());
    kv_heads_ = decoder.num_key_value_heads;
    head_size_ = decoder.head_size;
    draft_kv_heads_ = dflash2.num_key_value_heads;
    draft_head_size_ = dflash2.head_size;
    if (block_ <= 1 || draft_slots_ <= 0 || draft_slots_ >= block_)
      throw std::invalid_argument(
          "DFlash2Generator: model.dflash2 needs block_size > 1 and 0 < num_draft_tokens < block_size");
    if (cache_slots_ <= 0)
      throw std::invalid_argument("DFlash2Generator: model.dflash2.contiguous.max_cache_length is required");
    if (max_length_ <= 1 || block_ >= cache_slots_ ||
        max_length_ > static_cast<size_t>(cache_slots_ - block_))
      throw std::invalid_argument(
          "DFlash2Generator: max_length plus the draft block must fit in model.dflash2.contiguous.max_cache_length");
    if (eos_.empty())
      throw std::invalid_argument("DFlash2Generator: model.eos_token_id is required");
    mask_ = TokenId(dflash2.mask_token_id);
    ple_pad_ = decoder.ple_token_pad_id >= 0 ? decoder.ple_token_pad_id : model.pad_token_id;

    // The verify, rollback and draft graphs exchange device tensors directly,
    // so they must run on the decoder's device. All session options are built
    // before the device allocator is initialized, as Model does, because
    // appending a provider may reset that allocator.
    auto options = OrtSessionOptions::Create();
    device_ = Configure(config, decoder.session_options, *options);
    std::unique_ptr<OrtSessionOptions> draft_options;
    if (dflash2.session_options) {
      draft_options = OrtSessionOptions::Create();
      Configure(config, *dflash2.session_options, *draft_options);
    }
    // The drafter consumes block embeddings, so the embedding graph is required
    // even when the verify graph embeds tokens itself.
    const auto& embedding = model.embedding;
    const auto& embedding_session = embedding.session_options ? *embedding.session_options : decoder.session_options;
    auto embedding_options = OrtSessionOptions::Create();
    Configure(config, embedding_session, *embedding_options);
    if (device_) {
      EnsureDeviceOrtInit(*device_, config);
    }

    target_ = Open(env_, ResolveFile(config, contiguous.verify_filename, "model.dflash2.contiguous.verify_filename"),
                   *options);
    advance_ = Open(env_,
                    ResolveFile(config, contiguous.rollback_filename, "model.dflash2.contiguous.rollback_filename"),
                    *options);
    draft_ = Open(env_, ResolveFile(config, dflash2.filename, "model.dflash2.filename"),
                  draft_options ? *draft_options : *options);
    embedding_ = Open(env_, ResolveFile(config, embedding.filename, "model.embedding.filename"), *embedding_options);

    if (device_) {
      allocator_ = &device_->GetAllocator();
    } else {
      // A plugin provider outside the built-in table supplies no device
      // interface; allocate from its registered device instead.
      const auto& source = decoder.session_options;
      const auto provider = std::find_if(source.provider_options.begin(), source.provider_options.end(),
                                         [&](const auto& candidate) {
                                           return candidate.name != "CPU" &&
                                                  (source.providers.empty() ||
                                                   std::find(source.providers.begin(), source.providers.end(),
                                                             candidate.name) != source.providers.end());
                                         });
      if (provider == source.provider_options.end()) {
        allocator_ = &Ort::Allocator::GetWithDefaultOptions();
      } else {
        const auto devices = ApplyDeviceFiltering(*provider, FindRegisteredEpDevices(provider->name));
        const auto* memory_info = devices.empty() ? nullptr : devices.front()->GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
        if (!memory_info)
          throw std::runtime_error("DFlash2Generator: " + provider->name +
                                   " is not registered or does not expose a device allocator");
        owned_allocator_ = Ort::Allocator::Create(*target_, *memory_info);
        allocator_ = owned_allocator_.get();
      }
    }
    cpu_info_ = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    gpu_info_ = &allocator_->GetInfo();
    // Opaque devices cannot represent a row slice by adding a byte offset to
    // the tensor address. Keep the sliced outputs on the host for those EPs.
    // Plugin EPs can opt in if their advertised allocator returns raw pointers.
    const auto& entries = decoder.session_options.config_entries;
    const auto view_option = std::find_if(entries.rbegin(), entries.rend(), [](const auto& entry) {
      return entry.first == "genai.dflash2.offset_tensor_views";
    });
    const bool device_views = device_ ? device_->SupportsOffsetTensorViews()
                                     : view_option != entries.rend() && view_option->second == "1";
    row_allocator_ = device_views ? allocator_ : &Ort::Allocator::GetWithDefaultOptions();

    target_in_ = Ports(*target_, true);
    target_out_ = Ports(*target_, false);
    advance_in_ = Ports(*advance_, true);
    advance_out_ = Ports(*advance_, false);
    draft_in_ = Ports(*draft_, true);
    draft_out_ = Ports(*draft_, false);
    BindEmbedding(model);
    BindTarget(decoder, contiguous);
    BindDrafter(dflash2);
    Reset(static_cast<size_t>(draft_slots_));

    // Acquired last, as in Model: a failed construction never runs ~State.
    if (device_ && device_->GetType() == DeviceType::AMDGPU) {
      AcquireAMDGPUInterface();
      amdgpu_acquired_ = true;
    }
  }

  ~State() {
    // Device tensors and sessions reference the shared device allocator, so
    // they are released before the AMDGPU interface is torn down.
    target_values_.clear();
    draft_values_.clear();
    cache_.clear();
    recurrent_[0].clear();
    recurrent_[1].clear();
    next_taps_.reset();
    target_.reset();
    advance_.reset();
    draft_.reset();
    embedding_.reset();
    owned_allocator_.reset();
    if (amdgpu_acquired_)
      CloseAMDGPUInterface();
  }

  void BindEmbedding(const Config::Model& model) {
    const auto& embedding = model.embedding;
    const auto ports = Ports(*embedding_, true);
    embed_ids_ = Find(ports, embedding.inputs.input_ids).name;
    embed_out_ = embedding.outputs.embeddings;
    Find(Ports(*embedding_, false), embed_out_);
    for (const auto& p : ports) {
      if (p.name == embed_ids_)
        continue;
      if (p.name != embedding.inputs.image_features || p.shape.size() != 2)
        throw std::invalid_argument("DFlash2Generator: unsupported embedding input " + p.name);
      embed_image_ = p.name;
      image_width_ = p.shape[1] > 0 ? p.shape[1] : model.decoder.hidden_size;
      image_type_ = p.type;
      if (image_width_ <= 0)
        throw std::invalid_argument("DFlash2Generator: model.decoder.hidden_size is required for " + p.name);
    }
  }

  void BindTarget(const Config::Model::Decoder& decoder, const Config::Model::Dflash2::Contiguous& contiguous) {
    auto bound = [&](const std::string& name) { return TryFind(target_in_, name) ? name : std::string{}; };
    input_ids_ = bound(decoder.inputs.input_ids);
    inputs_embeds_ = bound(decoder.inputs.embeddings);
    attention_mask_ = bound(decoder.inputs.attention_mask);
    position_ids_ = bound(decoder.inputs.position_ids);
    rotary_position_ids_ = bound(decoder.inputs.rotary_position_ids);
    past_length_ = bound(decoder.inputs.past_sequence_length);
    if (input_ids_.empty() && inputs_embeds_.empty())
      throw std::invalid_argument("DFlash2Generator: the verify graph takes neither token ids nor embeddings");
    if (!position_ids_.empty())
      position_planes_ = PositionPlanes(Find(target_in_, position_ids_));
    if (!rotary_position_ids_.empty())
      rotary_planes_ = PositionPlanes(Find(target_in_, rotary_position_ids_));
    if (!past_length_.empty()) {
      past_length_type_ = Find(target_in_, past_length_).type;
      if (past_length_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
          past_length_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::invalid_argument("DFlash2Generator: " + past_length_ + " must be int32 or int64");
    }

    // Caches are written in place at past_sequence_length. Recurrent states
    // are double-buffered and replayed by the rollback graph on rejection.
    struct Template {
      const std::string& past;
      const std::string& present;
      bool in_place;
    };
    const Template templates[]{
        {decoder.inputs.past_key_names, decoder.outputs.present_key_names, true},
        {decoder.inputs.past_value_names, decoder.outputs.present_value_names, true},
        {decoder.inputs.past_indexer_names, decoder.outputs.present_indexer_names, true},
        {decoder.inputs.past_conv_names, decoder.outputs.present_conv_names, false},
        {decoder.inputs.past_recurrent_names, decoder.outputs.present_recurrent_names, false},
        {decoder.inputs.past_ple_conv_names, decoder.outputs.present_ple_conv_names, false},
    };
    for (int layer = 0; layer < decoder.num_hidden_layers; ++layer) {
      for (const auto& t : templates) {
        if (t.past.empty())
          continue;
        auto input = ComposeKeyValueName(t.past, layer);
        if (!TryFind(target_in_, input))
          continue;
        if (t.present.empty())
          throw std::invalid_argument("DFlash2Generator: no present name template for " + input);
        auto output = ComposeKeyValueName(t.present, layer);
        Find(target_out_, output);
        if (t.in_place) {
          shared_outputs_[input] = output;
        } else {
          Find(advance_in_, input);
          Find(advance_out_, output);
          state_outputs_[input] = output;
          rollback_outputs_[output] = input;
        }
      }
      if (decoder.inputs.past_ple_token_names.empty())
        continue;
      const auto* ple = TryFind(target_in_, ComposeKeyValueName(decoder.inputs.past_ple_token_names, layer));
      if (!ple)
        continue;
      if (!ple_input_.empty() || ple->shape.size() != 2 || ple->shape[1] <= 0 ||
          ple->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::invalid_argument("DFlash2Generator: unsupported PLE token input " + ple->name);
      ple_input_ = ple->name;
      ple_width_ = static_cast<size_t>(ple->shape[1]);
    }
    if (shared_outputs_.empty() && state_outputs_.empty())
      throw std::invalid_argument("DFlash2Generator: no verify graph state matches the model.decoder name templates");
    for (const auto& map : {&shared_outputs_, &state_outputs_}) {
      for (const auto& [input, output] : *map)
        prebound_outputs_.insert(output);
    }
    for (const auto& p : target_in_) {
      if (p.name == input_ids_ || p.name == inputs_embeds_ || p.name == attention_mask_ ||
          p.name == position_ids_ || p.name == rotary_position_ids_ || p.name == past_length_ ||
          p.name == ple_input_ || shared_outputs_.contains(p.name) || state_outputs_.contains(p.name))
        continue;
      throw std::invalid_argument("DFlash2Generator: unsupported verify graph input " + p.name);
    }

    next_tokens_ = contiguous.verify_outputs.next_tokens;
    aux_hidden_ = contiguous.verify_outputs.aux_hidden_states;
    if (Find(target_out_, next_tokens_).type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
      throw std::invalid_argument("DFlash2Generator: " + next_tokens_ + " must be int64");
    const auto& taps = Find(target_out_, aux_hidden_);
    if (taps.shape.size() != 3 || taps.shape[2] <= 0)
      throw std::invalid_argument("DFlash2Generator: " + aux_hidden_ + " must be [batch, rows, width]");
    tap_width_ = taps.shape[2];
    tap_type_ = taps.type;
    ElementSize(tap_type_);

    // The rollback graph replays the accepted prefix from per-row verify outputs.
    for (const auto& p : advance_in_) {
      if (state_outputs_.contains(p.name))
        continue;
      if (Find(target_out_, p.name).shape.size() < 2)
        throw std::invalid_argument("DFlash2Generator: rollback input " + p.name + " must be a per-row verify output");
      rollback_rows_.insert(p.name);
    }
  }

  void BindDrafter(const Config::Model::Dflash2& dflash2) {
    const auto& inputs = dflash2.contiguous.draft_inputs;
    const auto& outputs = dflash2.contiguous.draft_outputs;
    context_hidden_ = inputs.context_hidden_states;
    context_positions_ = inputs.context_position_ids;
    block_embeds_ = inputs.block_embeds;
    block_positions_ = inputs.block_position_ids;
    anchor_id_ = inputs.anchor_id;
    draft_ids_ = outputs.token_ids;
    draft_confidence_ = outputs.confidence;

    const auto& context = Find(draft_in_, context_hidden_);
    if (context.shape.size() != 3 || context.shape[2] != tap_width_ || context.type != tap_type_)
      throw std::invalid_argument("DFlash2Generator: " + context_hidden_ + " does not match " + aux_hidden_);
    Find(draft_in_, context_positions_);
    const auto& embeds = Find(draft_in_, block_embeds_);
    if (embeds.shape.size() != 3 || (embeds.shape[1] > 0 && embeds.shape[1] != block_))
      throw std::invalid_argument("DFlash2Generator: " + block_embeds_ + " must hold model.dflash2.block_size rows");
    Find(draft_in_, block_positions_);
    Find(draft_in_, anchor_id_);
    const auto& ids = Find(draft_out_, draft_ids_);
    if (ids.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || ids.shape.size() != 2 ||
        (ids.shape[1] > 0 && ids.shape[1] != draft_slots_))
      throw std::invalid_argument("DFlash2Generator: " + draft_ids_ +
                                  " must be int64 [1, model.dflash2.num_draft_tokens]");
    if (Find(draft_out_, draft_confidence_).type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::invalid_argument("DFlash2Generator: " + draft_confidence_ + " must be float");

    if (dflash2.num_hidden_layers <= 0)
      throw std::invalid_argument("DFlash2Generator: model.dflash2.num_hidden_layers is required");
    for (int layer = 0; layer < dflash2.num_hidden_layers; ++layer) {
      for (const auto& [past, present] : {std::pair{&inputs.past_key_names, &outputs.present_key_names},
                                          std::pair{&inputs.past_value_names, &outputs.present_value_names}}) {
        auto input = ComposeKeyValueName(*past, layer);
        auto output = ComposeKeyValueName(*present, layer);
        Find(draft_in_, input);
        Find(draft_out_, output);
        draft_cache_.emplace_back(input, output);
        draft_present_.insert(output);
      }
    }
    for (const auto& p : draft_in_) {
      const bool cache = std::any_of(draft_cache_.begin(), draft_cache_.end(),
                                     [&](const auto& entry) { return entry.first == p.name; });
      if (cache || p.name == context_hidden_ || p.name == context_positions_ || p.name == block_embeds_ ||
          p.name == block_positions_ || p.name == anchor_id_)
        continue;
      throw std::invalid_argument("DFlash2Generator: unsupported draft graph input " + p.name);
    }
  }

  int32_t TokenId(int64_t token) const {
    if (token < 0 || token > std::numeric_limits<int32_t>::max() || (vocab_ > 0 && token >= vocab_))
      throw std::runtime_error("DFlash2Generator: token is outside the model vocabulary");
    return static_cast<int32_t>(token);
  }

  template <typename T>
  static const T* HostOutput(const Values& values, const std::string& name, size_t count) {
    const auto& value = *values.at(name);
    if (value.GetTensorMemoryInfo().GetDeviceType() != OrtMemoryInfoDeviceType_CPU ||
        value.GetTensorTypeAndShapeInfo()->GetElementCount() != count)
      throw std::runtime_error("DFlash2Generator: unexpected output location or size for " + name);
    return value.GetTensorData<T>();
  }

  bool IsEos(int64_t token) const { return std::find(eos_.begin(), eos_.end(), token) != eos_.end(); }

  Value Allocate(const Shape& shape, ONNXTensorElementDataType type) const {
    return OrtValue::CreateTensor(*allocator_, shape, type);
  }

  Value Zeros(const Shape& shape, ONNXTensorElementDataType type) {
    auto value = Allocate(shape, type);
    auto count = value->GetTensorTypeAndShapeInfo()->GetElementCount();
    if (count) {
      auto zero = [&](OrtValue& tensor) {
        std::fill_n(static_cast<uint8_t*>(tensor.GetTensorMutableRawData()), count * ElementSize(type), uint8_t{0});
      };
      if (value->GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU) {
        zero(*value);
      } else {
        auto host = OrtValue::CreateTensor(Ort::Allocator::GetWithDefaultOptions(), shape, type);
        zero(*host);
        env_.CopyTensors({host.get()}, {value.get()}, nullptr);
      }
    }
    return value;
  }

  template <typename T>
  Value Host(std::span<T> data, const Shape& shape) const {
    return OrtValue::CreateTensor(*cpu_info_, data, shape);
  }

  Value Rows(OrtValue& value, size_t first, size_t count) const {
    auto info = value.GetTensorTypeAndShapeInfo();
    auto shape = info->GetShape();
    const auto type = info->GetElementType();
    if (shape.size() < 2 || shape[0] != 1 || first + count > static_cast<size_t>(shape[1]))
      throw std::runtime_error("DFlash2Generator: invalid row view");
    size_t row_bytes = ElementSize(type);
    for (size_t i = 2; i < shape.size(); ++i)
      row_bytes *= static_cast<size_t>(shape[i]);
    shape[1] = static_cast<int64_t>(count);
    auto* ptr = static_cast<uint8_t*>(value.GetTensorMutableRawData()) + first * row_bytes;
    return OrtValue::CreateTensor(value.GetTensorMemoryInfo(), ptr, count * row_bytes, shape, type);
  }

  Value Embed(std::span<int64_t> ids) {
    auto input = Host(ids, {1, static_cast<int64_t>(ids.size())});
    std::vector<const char*> names{embed_ids_.c_str()};
    std::vector<const OrtValue*> values{input.get()};
    Value image;
    if (!embed_image_.empty()) {
      image = OrtValue::CreateTensor(Ort::Allocator::GetWithDefaultOptions(), Shape{0, image_width_}, image_type_);
      names.push_back(embed_image_.c_str());
      values.push_back(image.get());
    }
    const char* output[]{embed_out_.c_str()};
    auto outputs = embedding_->Run(nullptr, names.data(), values.data(), names.size(), output, 1);
    return std::move(outputs.at(0));
  }

  // Caches are [batch, heads, slots, head_size] or [batch, slots, width].
  Shape CacheShape(const Port& port) const {
    Shape shape;
    if (port.shape.size() == 4)
      shape = {1, port.shape[1] > 0 ? port.shape[1] : kv_heads_, cache_slots_,
               port.shape[3] > 0 ? port.shape[3] : head_size_};
    else if (port.shape.size() == 3)
      shape = {1, cache_slots_, port.shape[2]};
    if (shape.empty() || std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }))
      throw std::invalid_argument("DFlash2Generator: cannot size cache " + port.name);
    return shape;
  }

  Shape StateShape(const Port& port) const {
    auto shape = port.shape;
    if (shape.empty())
      throw std::invalid_argument("DFlash2Generator: cannot size state " + port.name);
    shape[0] = 1;
    if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }))
      throw std::invalid_argument("DFlash2Generator: state " + port.name + " must have static dimensions");
    return shape;
  }

  Shape DraftCacheShape(const Port& port) const {
    if (port.shape.size() != 4)
      throw std::invalid_argument("DFlash2Generator: draft cache " + port.name + " must be rank 4");
    Shape shape{1, port.shape[1] > 0 ? port.shape[1] : draft_kv_heads_, 0,
                port.shape[3] > 0 ? port.shape[3] : draft_head_size_};
    if (shape[1] <= 0 || shape[3] <= 0)
      throw std::invalid_argument("DFlash2Generator: cannot size draft cache " + port.name);
    return shape;
  }

  void Reset(size_t max_draft_tokens) {
    if (max_draft_tokens == DFlash2Generator::kAllDraftTokens)
      max_draft_tokens = static_cast<size_t>(draft_slots_);
    if (max_draft_tokens > static_cast<size_t>(draft_slots_))
      throw std::invalid_argument("DFlash2Generator: max_draft_tokens must be in [0, " +
                                  std::to_string(draft_slots_) + "]");
    failed_ = true;
    stats_ = {};
    committed_.clear();
    emitted_.clear();
    pending_.clear();
    target_values_.clear();
    draft_values_.clear();
    next_taps_.reset();
    cache_.clear();
    recurrent_[0].clear();
    recurrent_[1].clear();
    drafter_length_ = tap_rows_ = 0;
    anchor_ = 0;
    parity_ = 0;
    primed_ = done_ = false;
    max_drafts_ = max_draft_tokens;
    for (const auto& p : target_in_) {
      if (shared_outputs_.contains(p.name)) {
        cache_[p.name] = Zeros(CacheShape(p), p.type);
      } else if (state_outputs_.contains(p.name)) {
        const auto shape = StateShape(p);
        recurrent_[0][p.name] = Zeros(shape, p.type);
        recurrent_[1][p.name] = Allocate(shape, p.type);
      }
    }
    if (max_drafts_) {
      for (const auto& [input, output] : draft_cache_) {
        const auto& p = Find(draft_in_, input);
        draft_values_[output] = Allocate(DraftCacheShape(p), p.type);
      }
    }
    failed_ = false;
  }

  void RunTarget(std::span<int64_t> ids, OrtValue* prefill_taps = nullptr) {
    auto io = OrtIoBinding::Create(*target_);
    const auto pos = static_cast<int64_t>(committed_.size());
    const auto rows = static_cast<int64_t>(ids.size());
    const auto total = pos + rows;
    // Host buffers are referenced by the bound tensors until Run() returns.
    std::vector<int64_t> positions, rotary, mask, context;
    std::array<int32_t, 1> length32{static_cast<int32_t>(pos)};
    std::array<int64_t, 1> length64{pos};
    std::vector<Value> inputs;
    auto bind = [&](const std::string& name, Value value) {
      io->BindInput(name.c_str(), *value);
      inputs.push_back(std::move(value));
    };
    if (!input_ids_.empty())
      bind(input_ids_, Host(ids, {1, rows}));
    if (!inputs_embeds_.empty())
      bind(inputs_embeds_, Embed(ids));
    if (!attention_mask_.empty()) {
      mask.assign(static_cast<size_t>(total), 1);
      bind(attention_mask_, Host(std::span{mask}, {1, total}));
    }
    if (!position_ids_.empty()) {
      positions = Positions(pos, rows, std::max<size_t>(position_planes_, 1));
      bind(position_ids_, Host(std::span{positions}, PositionShape(position_planes_, rows)));
    }
    if (!rotary_position_ids_.empty()) {
      rotary = Positions(0, total, std::max<size_t>(rotary_planes_, 1));
      bind(rotary_position_ids_, Host(std::span{rotary}, PositionShape(rotary_planes_, total)));
    }
    if (!past_length_.empty()) {
      if (past_length_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
        bind(past_length_, Host(std::span<int32_t>{length32}, {1}));
      else
        bind(past_length_, Host(std::span<int64_t>{length64}, {1}));
    }
    if (!ple_input_.empty()) {
      // The last committed tokens, right-aligned and left-padded.
      context.assign(ple_width_, ple_pad_);
      for (size_t i = 0; i < std::min(ple_width_, committed_.size()); ++i)
        context[ple_width_ - 1 - i] = committed_[committed_.size() - 1 - i];
      bind(ple_input_, Host(std::span{context}, {1, static_cast<int64_t>(ple_width_)}));
    }
    for (const auto& [name, value] : cache_) {
      io->BindInput(name.c_str(), *value);
      io->BindOutput(shared_outputs_.at(name).c_str(), *value);
    }
    for (const auto& [name, value] : recurrent_[parity_]) {
      io->BindInput(name.c_str(), *value);
      io->BindOutput(state_outputs_.at(name).c_str(), *recurrent_[1 - parity_].at(name));
    }
    for (const auto& p : target_out_) {
      if (prebound_outputs_.contains(p.name))
        continue;
      if (p.name == next_tokens_)
        io->BindOutput(p.name.c_str(), *cpu_info_);
      else if (p.name == aux_hidden_ && prefill_taps)
        io->BindOutput(p.name.c_str(), *prefill_taps);
      else if (p.name == aux_hidden_ || rollback_rows_.contains(p.name))
        io->BindOutput(p.name.c_str(), row_allocator_->GetInfo());
      else
        io->BindOutput(p.name.c_str(), *gpu_info_);
    }
    target_values_ = Run(*target_, *io);
  }

  void Advance(size_t kept) {
    const auto start = Clock::now();
    auto io = OrtIoBinding::Create(*advance_);
    Values views;
    for (const auto& p : advance_in_) {
      if (recurrent_[parity_].contains(p.name)) {
        io->BindInput(p.name.c_str(), *recurrent_[parity_].at(p.name));
      } else {
        auto value = Rows(*target_values_.at(p.name), 0, kept);
        io->BindInput(p.name.c_str(), *value);
        views.emplace(p.name, std::move(value));
      }
    }
    for (const auto& p : advance_out_) {
      auto state = rollback_outputs_.find(p.name);
      if (state != rollback_outputs_.end())
        io->BindOutput(p.name.c_str(), *recurrent_[1 - parity_].at(state->second));
      else
        io->BindOutput(p.name.c_str(), *gpu_info_);
    }
    io->SynchronizeInputs();
    advance_->Run(nullptr, *io);
    io->SynchronizeOutputs();
    ++stats_.target_reconciliation_forward_passes;
    stats_.total_reconciliation_ms += std::chrono::duration<float, std::milli>(Clock::now() - start).count();
  }

  std::vector<int64_t> Draft(size_t limit) {
    const auto start = Clock::now();
    auto io = OrtIoBinding::Create(*draft_);
    auto ctx = Positions(static_cast<int64_t>(drafter_length_), static_cast<int64_t>(tap_rows_));
    auto pos = Positions(static_cast<int64_t>(committed_.size()), block_);
    std::vector<int64_t> block_ids(static_cast<size_t>(block_), mask_);
    block_ids[0] = anchor_;
    std::array<int64_t, 1> anchor{anchor_};
    auto context_position = Host(std::span{ctx}, {1, static_cast<int64_t>(ctx.size())});
    auto block_position = Host(std::span{pos}, {1, block_});
    auto block_embeds = Embed(block_ids);
    auto anchor_value = Host(std::span<int64_t>{anchor}, {1, 1});
    auto taps = Rows(*next_taps_, 0, tap_rows_);
    io->BindInput(context_hidden_.c_str(), *taps);
    io->BindInput(context_positions_.c_str(), *context_position);
    io->BindInput(block_embeds_.c_str(), *block_embeds);
    io->BindInput(block_positions_.c_str(), *block_position);
    io->BindInput(anchor_id_.c_str(), *anchor_value);
    if (drafter_length_ + tap_rows_ != committed_.size())
      throw std::logic_error("DFlash2Generator: target and draft positions are inconsistent");
    for (const auto& [input, output] : draft_cache_)
      io->BindInput(input.c_str(), *draft_values_.at(output));
    for (const auto& p : draft_out_)
      io->BindOutput(p.name.c_str(), draft_present_.contains(p.name) ? *gpu_info_ : *cpu_info_);
    auto outputs = Run(*draft_, *io);
    ++stats_.draft_forward_passes;
    drafter_length_ += tap_rows_;
    const auto* ids = HostOutput<int64_t>(outputs, draft_ids_, draft_slots_);
    const auto* conf = HostOutput<float>(outputs, draft_confidence_, draft_slots_);
    std::vector<int64_t> drafts;
    for (size_t i = 0; i < limit; ++i) {
      if (i > 0 && conf[i] < threshold_)
        break;
      drafts.push_back(TokenId(ids[i]));
    }
    draft_values_ = std::move(outputs);
    stats_.total_draft_ms += std::chrono::duration<float, std::milli>(Clock::now() - start).count();
    return drafts;
  }

  void Queue(int64_t token) {
    pending_.push_back(TokenId(token));
    ++stats_.tokens_queued;
    if (IsEos(token) || emitted_.size() + pending_.size() == max_length_)
      done_ = true;
  }

  void RunRound() {
    const size_t remaining = max_length_ - emitted_.size();
    const size_t limit = std::min(max_drafts_, remaining);
    auto drafts = limit ? Draft(limit) : std::vector<int64_t>{};
    std::vector<int64_t> rows{anchor_};
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    const auto start = Clock::now();
    RunTarget(rows);
    stats_.total_target_ms += std::chrono::duration<float, std::milli>(Clock::now() - start).count();
    stats_.total_target_verify_ms = stats_.total_target_ms;
    ++stats_.target_forward_passes;
    ++stats_.target_verify_forward_passes;
    ++stats_.rounds;
    ++stats_.completed_rounds;
    stats_.draft_tokens_proposed += drafts.size();
    const auto* ids = HostOutput<int64_t>(target_values_, next_tokens_, rows.size());
    size_t accepted = 0;
    while (accepted < drafts.size() && drafts[accepted] == ids[accepted]) {
      Queue(drafts[accepted++]);
      if (done_)
        break;
    }
    stats_.draft_tokens_accepted += accepted;
    stats_.draft_tokens_evaluated += accepted + (!done_ && accepted < drafts.size() ? 1 : 0);
    if (!drafts.empty())
      ++stats_.acceptance_length_histogram.at(accepted);
    if (done_)
      return;
    if (accepted != drafts.size()) {
      if (!state_outputs_.empty())
        Advance(accepted + 1);
      ++stats_.correction_tokens;
      if (accepted)
        ++stats_.partial_accept_rounds;
      else
        ++stats_.zero_accept_rounds;
    } else if (!drafts.empty()) {
      ++stats_.full_accept_rounds;
      ++stats_.bonus_tokens;
    }
    parity_ = 1 - parity_;
    committed_.insert(committed_.end(), rows.begin(), rows.begin() + accepted + 1);
    anchor_ = TokenId(ids[accepted]);
    Queue(anchor_);
    tap_rows_ = accepted + 1;
    next_taps_ = std::move(target_values_.at(aux_hidden_));
  }

  void Append(std::span<const int32_t> input) {
    if (primed_ || input.empty() || input.size() >= max_length_)
      throw std::invalid_argument("DFlash2Generator: append one nonempty prompt shorter than max_length");
    std::vector<int64_t> ids;
    ids.reserve(input.size());
    for (auto id : input)
      ids.push_back(TokenId(id));
    next_taps_ = OrtValue::CreateTensor(*row_allocator_, Shape{1, static_cast<int64_t>(input.size()), tap_width_}, tap_type_);
    for (size_t offset = 0; offset < input.size(); offset += prefill_chunk_) {
      const auto count = std::min(prefill_chunk_, input.size() - offset);
      auto view = Rows(*next_taps_, offset, count);
      auto chunk = std::span{ids}.subspan(offset, count);
      RunTarget(chunk, view.get());
      committed_.insert(committed_.end(), chunk.begin(), chunk.end());
      parity_ = 1 - parity_;
      anchor_ = TokenId(HostOutput<int64_t>(target_values_, next_tokens_, count)[count - 1]);
    }
    target_values_.clear();
    emitted_.assign(input.begin(), input.end());
    tap_rows_ = input.size();
    primed_ = true;
    Queue(anchor_);
  }

  OrtEnv& env_{GetOrtEnv()};
  size_t max_length_, max_drafts_{}, prefill_chunk_{};
  float threshold_{};
  int64_t cache_slots_{}, block_{}, draft_slots_{}, mask_{}, vocab_{}, ple_pad_{};
  int64_t kv_heads_{}, head_size_{}, draft_kv_heads_{}, draft_head_size_{};
  int64_t tap_width_{}, image_width_{}, anchor_{};
  ONNXTensorElementDataType tap_type_{}, image_type_{}, past_length_type_{};
  std::vector<int64_t> eos_;
  DeviceInterface* device_{};
  bool amdgpu_acquired_{};
  std::unique_ptr<OrtSession> target_, advance_, draft_, embedding_;
  std::unique_ptr<Ort::Allocator> owned_allocator_;
  Ort::Allocator* allocator_{};
  Ort::Allocator* row_allocator_{};
  std::unique_ptr<OrtMemoryInfo> cpu_info_;
  const OrtMemoryInfo* gpu_info_{};
  std::vector<Port> target_in_, target_out_, advance_in_, advance_out_, draft_in_, draft_out_;

  // Graph port names resolved from the config; empty means the graph lacks the port.
  std::string input_ids_, inputs_embeds_, attention_mask_, position_ids_, rotary_position_ids_, past_length_;
  std::string ple_input_, next_tokens_, aux_hidden_;
  std::string embed_ids_, embed_image_, embed_out_;
  std::string context_hidden_, context_positions_, block_embeds_, block_positions_, anchor_id_;
  std::string draft_ids_, draft_confidence_;
  size_t position_planes_{}, rotary_planes_{}, ple_width_{};

  std::unordered_map<std::string, std::string> shared_outputs_, state_outputs_, rollback_outputs_;
  std::unordered_set<std::string> prebound_outputs_, draft_present_, rollback_rows_;
  std::vector<std::pair<std::string, std::string>> draft_cache_;
  Values cache_, recurrent_[2], target_values_, draft_values_;
  Value next_taps_;
  std::vector<int64_t> committed_;
  std::vector<int32_t> emitted_;
  std::deque<int32_t> pending_;
  size_t drafter_length_{}, tap_rows_{};
  size_t parity_{};
  bool primed_{}, done_{}, failed_{};
  SpeculativeStats stats_;
};

DFlash2Generator::DFlash2Generator(const Config& config, size_t max_length,
                                   std::optional<float> confidence_threshold)
    : state_{std::make_unique<State>(config, max_length, confidence_threshold)} {}
DFlash2Generator::~DFlash2Generator() = default;

void DFlash2Generator::Reset(size_t max_draft_tokens) { state_->Reset(max_draft_tokens); }

void DFlash2Generator::AppendTokens(std::span<const int32_t> input_ids) {
  if (state_->failed_)
    throw std::logic_error("DFlash2Generator: reset after a failed run");
  try {
    state_->Append(input_ids);
  } catch (...) {
    state_->failed_ = true;
    throw;
  }
}

void DFlash2Generator::GenerateNextToken() {
  auto& state = *state_;
  if (!state.primed_ || state.failed_)
    throw std::logic_error("DFlash2Generator: append tokens before generating, or reset after a failure");
  try {
    if (state.pending_.empty() && !state.done_)
      state.RunRound();
    if (!state.pending_.empty()) {
      state.emitted_.push_back(state.pending_.front());
      state.pending_.pop_front();
      ++state.stats_.tokens_emitted;
    }
  } catch (...) {
    state.failed_ = true;
    throw;
  }
}

bool DFlash2Generator::IsDone() const { return state_->done_ && state_->pending_.empty(); }
std::span<const int32_t> DFlash2Generator::GetSequence() const { return state_->emitted_; }

SpeculativeStats DFlash2Generator::GetSpeculativeStats() const {
  auto stats = state_->stats_;
  stats.tokens_buffered = state_->pending_.size();
  if (stats.draft_tokens_proposed)
    stats.acceptance_rate = static_cast<float>(stats.draft_tokens_accepted) / stats.draft_tokens_proposed;
  stats.effective_k = state_->max_drafts_;
  if (stats.rounds)
    stats.avg_draft_tokens_per_round = static_cast<float>(stats.draft_tokens_proposed) / stats.rounds;
  return stats;
}

}  // namespace Generators
