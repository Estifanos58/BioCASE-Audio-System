#include <cstdint>
#include <cstdio>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "model_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// PROVISIONAL — ESP32-S3 Full-INT8 DS-CNN Toolchain Feasibility Spike ONLY.
// Random weights, synthetic calibration data ONLY. Zero dataset audio.
// No accuracy claim. Hardware decision remains unapproved.

namespace {

constexpr char kTag[] = "biocase_dscnn_spike";
// Provisional budget: < 256 KB internal SRAM tensor arena.
constexpr int kTensorArenaSize = 256 * 1024;
alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

// Expected single-window NHWC input shape derived by extract_features() (1.5 s @ 16 kHz ei_mfe).
constexpr int kExpectedBatch = 1;
constexpr int kExpectedMels = 40;
constexpr int kExpectedFrames = 72;
constexpr int kExpectedChannels = 1;
constexpr int kExpectedInputBytes = kExpectedBatch * kExpectedMels * kExpectedFrames * kExpectedChannels;

constexpr int kWarmupRuns = 3;
constexpr int kTimedRuns = 20;

void sort_int64(int64_t* arr, int n) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (arr[j] < arr[i]) {
                int64_t tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
            }
        }
    }
}

}  // namespace

extern "C" void app_main(void) {
    tflite::InitializeTarget();

    const tflite::Model* model = tflite::GetModel(g_dscnn_int8_model_data);
    if (model == nullptr) {
        ESP_LOGE(kTag, "GetModel() returned null");
        return;
    }
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(kTag, "Model schema version %lu != supported %d",
                 static_cast<unsigned long>(model->version()),
                 TFLITE_SCHEMA_VERSION);
        return;
    }

    // Register ONLY the exact 5 operators emitted in dscnn_single_window_random_full_int8.tflite:
    // CONV_2D (4), DEPTHWISE_CONV_2D (3), FULLY_CONNECTED (1), MEAN (1), PAD (2).
    static tflite::MicroMutableOpResolver<5> resolver;
    if (resolver.AddConv2D() != kTfLiteOk) return;
    if (resolver.AddDepthwiseConv2D() != kTfLiteOk) return;
    if (resolver.AddFullyConnected() != kTfLiteOk) return;
    if (resolver.AddMean() != kTfLiteOk) return;
    if (resolver.AddPad() != kTfLiteOk) return;

    static tflite::MicroInterpreter interpreter(
        model, resolver, g_tensor_arena, kTensorArenaSize);

    const size_t free_internal_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(kTag, "AllocateTensors() failed within %d byte arena", kTensorArenaSize);
        return;
    }

    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);
    if (input == nullptr || output == nullptr || input->dims == nullptr || output->dims == nullptr) {
        ESP_LOGE(kTag, "Null input/output tensor or dims");
        return;
    }
    if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8) {
        ESP_LOGE(kTag, "Expected INT8 I/O tensors, got input=%d output=%d",
                 static_cast<int>(input->type), static_cast<int>(output->type));
        return;
    }
    if (input->dims->size != 4 ||
        input->dims->data[0] != kExpectedBatch ||
        input->dims->data[1] != kExpectedMels ||
        input->dims->data[2] != kExpectedFrames ||
        input->dims->data[3] != kExpectedChannels ||
        input->bytes != kExpectedInputBytes) {
        ESP_LOGE(kTag, "Unexpected input tensor shape or byte size (bytes=%u, expected=%d)",
                 static_cast<unsigned>(input->bytes), kExpectedInputBytes);
        return;
    }
    if (output->dims->size < 1) {
        ESP_LOGE(kTag, "Output tensor has invalid dims->size=%d", output->dims->size);
        return;
    }

    // Fill with deterministic synthetic INT8 pattern (no dataset audio).
    auto fill_input = [&]() {
        for (int i = 0; i < kExpectedInputBytes; ++i) {
            input->data.int8[i] = static_cast<int8_t>((i % 256) - 128);
        }
    };

    for (int i = 0; i < kWarmupRuns; ++i) {
        // TFLM GreedyMemoryPlanner may alias input tensor memory with scratch buffers.
        fill_input();
        if (interpreter.Invoke() != kTfLiteOk) {
            ESP_LOGE(kTag, "Warmup Invoke() failed at iter %d", i);
            return;
        }
    }

    int64_t times_us[kTimedRuns];
    for (int i = 0; i < kTimedRuns; ++i) {
        fill_input();
        const int64_t t0 = esp_timer_get_time();
        if (interpreter.Invoke() != kTfLiteOk) {
            ESP_LOGE(kTag, "Timed Invoke() failed at iter %d", i);
            return;
        }
        times_us[i] = esp_timer_get_time() - t0;
    }
    sort_int64(times_us, kTimedRuns);
    const double median_ms = 0.5 * (times_us[kTimedRuns / 2 - 1] + times_us[kTimedRuns / 2]) / 1000.0;
    const double worst_ms = times_us[kTimedRuns - 1] / 1000.0;

    ESP_LOGI(kTag, "model_bytes=%u", static_cast<unsigned>(g_dscnn_int8_model_data_len));
    ESP_LOGI(kTag, "arena_used_bytes=%u / %d",
             static_cast<unsigned>(interpreter.arena_used_bytes()), kTensorArenaSize);
    ESP_LOGI(kTag, "free_internal_sram_before_bytes=%u", static_cast<unsigned>(free_internal_before));
    ESP_LOGI(kTag, "latency_median_ms=%.3f latency_worst_ms=%.3f", median_ms, worst_ms);

    const float out_scale = output->params.scale;
    const int32_t out_zp = output->params.zero_point;
    const int num_outputs = output->dims->data[output->dims->size - 1];
    for (int c = 0; c < num_outputs; ++c) {
        const int8_t q = output->data.int8[c];
        const float deq = (static_cast<int32_t>(q) - out_zp) * out_scale;
        ESP_LOGI(kTag, "output[%d]: int8=%d dequant=%.6f", c, static_cast<int>(q), deq);
    }
}
