#pragma once

#include <Arduino.h>
#include <functional>

// Mic: the Sense board's PDM microphone → 16 kHz mono s16le frames.
//
// A capture task reads the I2S peripheral in 30 ms chunks and drops each one
// into a queue; loop() drains the queue and ships frames to the brain
// (the WebSocket client isn't safe to call from another task).

class Mic {
 public:
  static const size_t FRAME_SAMPLES = 480;  // 30 ms at 16 kHz
  static const size_t FRAME_BYTES = FRAME_SAMPLES * 2;

  void begin(uint8_t clkPin, uint8_t dataPin, float gain);
  void setStreaming(bool on) { streaming_ = on; }
  bool streaming() const { return streaming_; }

  // Pops one captured frame into `out` (FRAME_BYTES). Returns false if none. `played` gets where the speaker was in
  // the line it was playing (Speaker::played) when the frame was captured, or NOT_TALKING.
  static const uint32_t NOT_TALKING = 0xFFFFFFFF;
  bool nextFrame(uint8_t* out, uint32_t* played);

  // Where the speaker is right now, or NOT_TALKING. Frames captured while it plays keep the microphone's own level
  // (no gain): his voice is right next to it, and with the gain it would clip.
  void setPlayed(std::function<uint32_t()> played) { played_ = std::move(played); }

  // RMS (0..1) of the most recent frame, for level checks over serial.
  float level() const { return level_; }

 private:
  static void taskEntry(void* self);
  void task();

  struct Frame {
    uint32_t played;
    int16_t samples[FRAME_SAMPLES];
  };
  std::function<uint32_t()> played_;
  QueueHandle_t queue_ = nullptr;
  volatile bool streaming_ = false;
  volatile float level_ = 0.0f;
  float gain_ = 1.0f;
};
