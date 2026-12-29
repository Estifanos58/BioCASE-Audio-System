// Host-side TensorFlow Lite Micro validation harness for BioCASE full-INT8 models.
// Modes:
//   --mode dscnn (default): registers ONLY the exact 5 DS-CNN spike operators (CONV_2D, DEPTHWISE_CONV_2D,
//                           FULLY_CONNECTED, MEAN, PAD).
//   --mode mobilenetv3:     registers the extended integer operator set for MobileNetV3-Large encoder
//                           and gated attention MIL head (no float fallback operators).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "tensorflow/lite/micro/system_setup.h"

namespace {

constexpr int kDefaultArenaBytes = 256 * 1024;
constexpr int kMaxArenaBytes = 16 * 1024 * 1024;

bool read_binary_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize size = ifs.tellg();
    if (size <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<std::size_t>(size));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), size));
}

void print_error_json(const std::string& msg) {
    std::cout << "{\"status\":\"error\",\"message\":\"" << msg << "\"}\n";
}

void print_int_array(const int* data, int n) {
    std::cout << "[";
    for (int i = 0; i < n; ++i) {
        if (i > 0) std::cout << ",";
        std::cout << data[i];
    }
    std::cout << "]";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string input_bin_path;
    std::string mode = "dscnn";
    int arena_bytes = kDefaultArenaBytes;
    int expected_mels = 40;
    int expected_frames = 72;
    int expected_channels = 1;
    int benchmark_runs = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--input-bin" && i + 1 < argc) {
            input_bin_path = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--arena-bytes" && i + 1 < argc) {
            arena_bytes = std::atoi(argv[++i]);
        } else if (arg == "--expected-mels" && i + 1 < argc) {
            expected_mels = std::atoi(argv[++i]);
        } else if (arg == "--expected-frames" && i + 1 < argc) {
            expected_frames = std::atoi(argv[++i]);
        } else if (arg == "--expected-channels" && i + 1 < argc) {
            expected_channels = std::atoi(argv[++i]);
        } else if (arg == "--benchmark-runs" && i + 1 < argc) {
            benchmark_runs = std::max(1, std::atoi(argv[++i]));
        } else {
            print_error_json("Unknown or incomplete CLI argument: " + arg);
            return 2;
        }
    }

    if (model_path.empty()) {
        print_error_json("Missing required --model argument");
        return 2;
    }
    if (arena_bytes <= 0 || arena_bytes > kMaxArenaBytes) {
        print_error_json("Invalid --arena-bytes value");
        return 2;
    }

    tflite::InitializeTarget();

    std::vector<uint8_t> model_buf;
    if (!read_binary_file(model_path, model_buf)) {
        print_error_json("Failed to read model file: " + model_path);
        return 3;
    }

    const tflite::Model* model = tflite::GetModel(model_buf.data());
    if (model == nullptr) {
        print_error_json("tflite::GetModel() returned null");
        return 4;
    }
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        print_error_json("Model schema version mismatch");
        return 4;
    }

    // Select strict minimal operator resolver by mode.
    tflite::MicroOpResolver* resolver_ptr = nullptr;
    static tflite::MicroMutableOpResolver<5> dscnn_resolver;
    static tflite::MicroMutableOpResolver<20> mbv3_resolver;
    if (mode == "dscnn") {
        if (dscnn_resolver.AddConv2D() != kTfLiteOk) return 5;
        if (dscnn_resolver.AddDepthwiseConv2D() != kTfLiteOk) return 5;
        if (dscnn_resolver.AddFullyConnected() != kTfLiteOk) return 5;
        if (dscnn_resolver.AddMean() != kTfLiteOk) return 5;
        if (dscnn_resolver.AddPad() != kTfLiteOk) return 5;
        resolver_ptr = &dscnn_resolver;
    } else if (mode == "mobilenetv3") {
        // NOTE: Pinned tflite-micro (0afb6241) has NO AddRelu0To1() op!
        // encoder_f*_int8.tflite emitted RELU_0_TO_1 (from timm Hardsigmoid SE gate),
        // verified as a real TFLM incompatibility in CI run 52489680885.
        // All other emitted encoder + mil_head ops (including SUM) are registered below.
        if (mbv3_resolver.AddAdd() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddConv2D() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddDepthwiseConv2D() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddFullyConnected() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddHardSwish() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddLogistic() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddMean() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddMul() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddPad() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddQuantize() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddDequantize() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddRelu() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddRelu6() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddReshape() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddShape() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddSoftmax() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddSub() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddSum() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddTanh() != kTfLiteOk) return 5;
        if (mbv3_resolver.AddTranspose() != kTfLiteOk) return 5;
        resolver_ptr = &mbv3_resolver;
    } else {
        print_error_json("Unsupported --mode: " + mode);
        return 2;
    }

    alignas(16) std::vector<uint8_t> tensor_arena(static_cast<std::size_t>(arena_bytes));
    // Ensure 16-byte alignment for arena pointer.
    uint8_t* aligned_arena = tensor_arena.data();
    std::size_t aligned_size = tensor_arena.size();
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(aligned_arena) % 16;
    if (misalign != 0) {
        const std::size_t shift = 16 - misalign;
        if (shift >= aligned_size) {
            print_error_json("Arena too small for 16-byte alignment");
            return 6;
        }
        aligned_arena += shift;
        aligned_size -= shift;
    }

    tflite::MicroInterpreter interpreter(model, *resolver_ptr, aligned_arena, aligned_size);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        print_error_json("AllocateTensors() failed within arena budget");
        return 6;
    }

    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);
    if (input == nullptr || output == nullptr || input->dims == nullptr || output->dims == nullptr) {
        print_error_json("Null input/output tensor or dims");
        return 7;
    }
    if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) {
        print_error_json("Expected INT8 input and output tensors");
        return 7;
    }
    if (input->params.scale <= 0.0f || output->params.scale <= 0.0f) {
        print_error_json("Invalid non-positive quantization scale");
        return 7;
    }
    if (mode == "dscnn") {
        const int expected_bytes = expected_mels * expected_frames * expected_channels;
        if (input->dims->size != 4 ||
            input->dims->data[0] != 1 ||
            input->dims->data[1] != expected_mels ||
            input->dims->data[2] != expected_frames ||
            input->dims->data[3] != expected_channels ||
            static_cast<int>(input->bytes) != expected_bytes) {
            print_error_json("Unexpected input tensor shape or byte size");
            return 7;
        }
    }

    std::vector<uint8_t> saved_input(static_cast<std::size_t>(input->bytes));
    if (!input_bin_path.empty()) {
        std::vector<uint8_t> in_buf;
        if (!read_binary_file(input_bin_path, in_buf)) {
            print_error_json("Failed to read --input-bin file");
            return 8;
        }
        if (in_buf.size() != static_cast<std::size_t>(input->bytes)) {
            print_error_json("Input binary byte size does not match tensor bytes");
            return 8;
        }
        saved_input = std::move(in_buf);
    } else {
        for (int i = 0; i < static_cast<int>(input->bytes); ++i) {
            saved_input[static_cast<std::size_t>(i)] = static_cast<uint8_t>(static_cast<int8_t>((i % 256) - 128));
        }
    }
    std::memcpy(input->data.int8, saved_input.data(), input->bytes);

    bool input_mutated_by_invoke = false;
    double total_invoke_ms = 0.0;
    for (int r = 0; r < benchmark_runs; ++r) {
        if (r > 0) {
            // TFLM GreedyMemoryPlanner may alias the input tensor buffer with scratch memory.
            // Always restore the original INT8 input bytes before every Invoke().
            std::memcpy(input->data.int8, saved_input.data(), input->bytes);
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (interpreter.Invoke() != kTfLiteOk) {
            print_error_json("interpreter.Invoke() failed");
            return 9;
        }
        const auto t1 = std::chrono::steady_clock::now();
        total_invoke_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (r == 0 && std::memcmp(input->data.int8, saved_input.data(), input->bytes) != 0) {
            input_mutated_by_invoke = true;
        }
    }
    const double mean_latency_ms = total_invoke_ms / static_cast<double>(benchmark_runs);

    const int n_out = static_cast<int>(output->bytes);
    std::cout << "{";
    std::cout << "\"status\":\"ok\",";
    std::cout << "\"mode\":\"" << mode << "\",";
    std::cout << "\"schema_version\":" << model->version() << ",";
    std::cout << "\"model_bytes\":" << model_buf.size() << ",";
    std::cout << "\"arena_budget_bytes\":" << aligned_size << ",";
    std::cout << "\"arena_used_bytes\":" << interpreter.arena_used_bytes() << ",";
    std::cout << "\"host_mean_latency_ms\":" << mean_latency_ms << ",";
    std::cout << "\"input_mutated_by_invoke\":" << (input_mutated_by_invoke ? "true" : "false") << ",";
    std::cout << "\"input_dtype\":\"int8\",";
    std::cout << "\"input_shape\":";
    print_int_array(input->dims->data, input->dims->size);
    std::cout << ",\"input_quant\":{\"scale\":" << input->params.scale
              << ",\"zero_point\":" << input->params.zero_point << "},";
    std::cout << "\"output_dtype\":\"int8\",";
    std::cout << "\"output_shape\":";
    print_int_array(output->dims->data, output->dims->size);
    std::cout << ",\"output_quant\":{\"scale\":" << output->params.scale
              << ",\"zero_point\":" << output->params.zero_point << "},";
    std::cout << "\"outputs_int8\":[";
    for (int c = 0; c < n_out; ++c) {
        if (c > 0) std::cout << ",";
        std::cout << static_cast<int>(output->data.int8[c]);
    }
    std::cout << "],\"outputs_dequant\":[";
    for (int c = 0; c < n_out; ++c) {
        if (c > 0) std::cout << ",";
        const float deq = (static_cast<int32_t>(output->data.int8[c]) - output->params.zero_point) * output->params.scale;
        std::cout << deq;
    }
    std::cout << "]}\n";
    return 0;
}
