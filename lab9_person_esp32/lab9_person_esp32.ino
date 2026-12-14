// Lab 9: Person detection (Visual Wake Words) on ESP32 with the laptop camera
//
// The laptop captures a webcam frame, turns it into 96 x 96 grayscale and sends it
// over USB serial. The ESP32 runs the int8 person detection model with
// TensorFlow Lite Micro, switches the LED on GPIO 2, and sends the score back.
//
// Packet from laptop : 0xA5 0x5A + 9216 bytes (96 x 96 grayscale, 0..255, row by row)
// Reply to laptop    : RES,<person>,<no_person>,<PERSON|NO_PERSON>,<inference_us>,<led 0/1>
// Info (on boot, or when the laptop sends 'I'):
//                      READY,model_bytes=...,arena_size=...,arena_used=...
//
// Library: TensorFlowLite_ESP32 (tanakamasayuki) 1.0.0. Board: ESP32 Dev Module.

#include <TensorFlowLite_ESP32.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>

#include "person_detect_model_data.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ---------------- settings ----------------
const long  BAUD        = 921600;   // must match BAUD in lab9_camera.py
const int   LED_PIN     = 2;        // on-board LED
const float THRESHOLD   = 0.60;     // person score needed to switch the LED on
const int   IMG_W       = 96;
const int   IMG_H       = 96;
const int   IMG_BYTES   = IMG_W * IMG_H;          // 9216
const int   PERSON_IDX  = 1;                      // model output: [no_person, person]
const int   NO_PERSON_IDX = 0;
constexpr int kArenaSize = 100 * 1024;            // tensor arena (RAM for activations)
const uint8_t SYNC1 = 0xA5, SYNC2 = 0x5A;

// ---------------- TFLite Micro objects ----------------
namespace {
tflite::ErrorReporter*   error_reporter = nullptr;
const tflite::Model*     model          = nullptr;
tflite::MicroInterpreter* interpreter   = nullptr;
TfLiteTensor*            input          = nullptr;
TfLiteTensor*            output         = nullptr;
uint8_t*                 tensor_arena   = nullptr;
uint8_t                  frame[IMG_BYTES];
bool                     model_ok       = false;
}

void printInfo() {
  if (!model_ok) { Serial.println("ERROR,model not loaded"); return; }
  Serial.printf("READY,model_bytes=%d,arena_size=%d,arena_used=%u,free_heap=%u\n",
                g_person_detect_model_data_len, kArenaSize,
                (unsigned)interpreter->arena_used_bytes(),
                (unsigned)ESP.getFreeHeap());
}

void setup() {
  Serial.setRxBufferSize(IMG_BYTES + 512);   // hold a whole frame
  Serial.begin(BAUD);
  Serial.setTimeout(2000);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  delay(500);

  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR,model schema version mismatch");
    return;
  }

  tensor_arena = (uint8_t*)heap_caps_malloc(kArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (tensor_arena == nullptr) {
    Serial.printf("ERROR,could not allocate %d byte arena\n", kArenaSize);
    return;
  }

  // Only the 5 operations this model uses
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR,AllocateTensors failed (increase kArenaSize)");
    return;
  }
  input  = interpreter->input(0);
  output = interpreter->output(0);
  model_ok = true;
  printInfo();
}

// Wait for 0xA5 0x5A. Answers 'I' with the info line on the way.
bool waitForSync() {
  int prev = -1;
  while (Serial.available()) {
    int b = Serial.read();
    if (b == 'I') { printInfo(); prev = -1; continue; }
    if (prev == SYNC1 && b == SYNC2) return true;
    prev = b;
  }
  return false;
}

void loop() {
  if (!model_ok || !waitForSync()) { delay(1); return; }

  size_t got = Serial.readBytes(frame, IMG_BYTES);
  if (got != IMG_BYTES) {
    Serial.printf("ERROR,short frame %u/%d\n", (unsigned)got, IMG_BYTES);
    return;
  }

  // uint8 pixel (0..255) -> int8 model input (-128..127)
  for (int i = 0; i < IMG_BYTES; i++) input->data.int8[i] = (int8_t)(frame[i] - 128);

  int64_t t0 = esp_timer_get_time();
  if (interpreter->Invoke() != kTfLiteOk) { Serial.println("ERROR,Invoke failed"); return; }
  int64_t inference_us = esp_timer_get_time() - t0;

  // int8 output -> probability
  float scale = output->params.scale;
  int   zp    = output->params.zero_point;
  float person    = (output->data.int8[PERSON_IDX]    - zp) * scale;
  float no_person = (output->data.int8[NO_PERSON_IDX] - zp) * scale;

  bool detected = person >= THRESHOLD;
  digitalWrite(LED_PIN, detected ? HIGH : LOW);

  Serial.printf("RES,%.3f,%.3f,%s,%lld,%d\n", person, no_person,
                detected ? "PERSON" : "NO_PERSON", (long long)inference_us, detected ? 1 : 0);
}
