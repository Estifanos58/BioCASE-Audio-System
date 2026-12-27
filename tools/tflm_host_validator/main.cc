// Host-side TensorFlow Lite Micro validation harness for BioCASE full-INT8 DS-CNN models.
// Registers ONLY the exact 5 required operators matching firmware/esp32s3_dscnn_spike/main/main.cc:
// CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MEAN, PAD.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr int kDefaultArenaBytes = 256 * 1024;
constexpr int kMaxArenaBytes = 4 * 1024 * 1024;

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
    int arena_bytes = kDefaultArenaBytes;
    int expected_mels = 40;
    int expected_frames = 72;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--input-bin" && i + 1 < argc) {
            input_bin_path = argv[++i];
        } else if (arg == "--arena-bytes" && i + 1 < argc) {
            arena_bytes = std::atoi(argv[++i]);
        } else if (arg == "--expected-mels" && i + 1 < argc) {
            expected_mels = std::atoi(argv[++i]);
        } else if (arg == "--expected-frames" && i + 1 < argc) {
            expected_frames = std::atoi(argv[++i]);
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

    // Register ONLY the exact 5 operators emitted by BioCASE DS-CNN INT8 export.
    static tflite::MicroMutableOpResolver<5> resolver;
    if (resolver.AddConv2D() != kTfLiteOk) return 5;
    if (resolver.AddDepthwiseConv2D() != kTfLiteOk) return 5;
    if (resolver.AddFullyConnected() != kTfLiteOk) return 5;
    if (resolver.AddMean() != kTfLiteOk) return 5;
    if (resolver.AddPad() != kTfLiteOk) return 5;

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

    tflite::MicroInterpreter interpreter(model, resolver, aligned_arena, aligned_size);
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
    const int expected_bytes = expected_mels * expected_frames;
    if (input->dims->size != 4 ||
        input->dims->data[0] != 1 ||
        input->dims->data[1] != expected_mels ||
        input->dims->data[2] != expected_frames ||
        input->dims->data[3] != 1 ||
        static_cast<int>(input->bytes) != expected_bytes) {
        print_error_json("Unexpected input tensor shape or byte size");
        return 7;
    }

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
        std::memcpy(input->data.int8, in_buf.data(), input->bytes);
    } else {
        for (int i = 0; i < static_cast<int>(input->bytes); ++i) {
            input->data.int8[i] = static_cast<int8_t>((i % 256) - 128);
        }
    }

    if (interpreter.Invoke() != kTfLiteOk) {
        print_error_json("interpreter.Invoke() failed");
        return 9;
    }

    const int n_out = output->dims->data[output->dims->size - 1];
    std::cout << "{";
    std::cout << "\"status\":\"ok\",";
    std::cout << "\"schema_version\":" << model->version() << ",";
    std::cout << "\"model_bytes\":" << model_buf.size() << ",";
    std::cout << "\"arena_budget_bytes\":" << aligned_size << ",";
    std::cout << "\"arena_used_bytes\":" << interpreter.arena_used_bytes() << ",";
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
