// The phone page's sound, off the main thread: the microphone as the robot sends it, and his voice as the robot
// plays it. Both sides are 16 kHz mono; the phone runs at its own rate (usually 48 kHz), so each converts.
const RATE = 16000;

// Microphone -> 30 ms frames of 16-bit samples. (The page low-passes it first, so nothing folds back down.)
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / RATE; this.pos = 0; this.last = 0;
    this.frame = new Int16Array(480); this.n = 0;
  }
  process(inputs) {
    const x = inputs[0][0];
    if (!x) return true;
    // pos: where the next output sample falls, counted from x[0]; -1 is the last sample of the block before
    while (this.pos < x.length - 1) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = i < 0 ? this.last : x[i], v = a + (x[i + 1] - a) * f;
      this.frame[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      if (this.n === 480) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(480); this.n = 0;
      }
      this.pos += this.step;
    }
    this.pos -= x.length; this.last = x[x.length - 1];
    return true;
  }
}
registerProcessor("mic", Mic);

// His voice: a queue of samples. Waits for a small head start, plays, and says when the line is over.
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.on = false; this.reset(); this.ahead = RATE * 0.25;
    this.port.onmessage = e => {
      const m = e.data;
      if (m === "begin") { this.reset(); this.on = true; }
      else if (m === "end") this.ended = true;
      else if (m === "stop") { this.on = false; this.reset(); }
      else if (this.on) { this.chunks.push(m); this.have += m.length; }
    };
  }
  reset() {
    this.chunks = []; this.have = 0; this.at = 0; this.frac = 1; this.a = 0; this.b = 0;
    this.ended = false; this.playing = false; this.dry = 0; this.energy = 0; this.count = 0;
  }
  next() {   // the next 16 kHz sample, or null when there is none yet
    if (!this.chunks.length) return null;
    const c = this.chunks[0], v = c[this.at++] / 32768;
    this.have--;
    if (this.at >= c.length) { this.chunks.shift(); this.at = 0; }
    return v;
  }
  process(_, outputs) {
    const out = outputs[0][0];
    if (!this.on) return true;
    if (!this.playing) {
      if (this.have < this.ahead && !this.ended) return true;
      this.playing = true;
    }
    for (let i = 0; i < out.length; ++i) {
      while (this.frac >= 1) {
        const v = this.next();
        if (v === null) {
          if (this.ended) {
            this.port.postMessage({ done: true, dry: Math.round(this.dry / sampleRate * 1000) });
            this.on = false;
            return true;
          }
          this.dry += out.length - i;    // the network fell behind: silence until more arrives
          return true;
        }
        this.a = this.b; this.b = v; this.frac -= 1;
      }
      const v = this.a + (this.b - this.a) * this.frac;
      out[i] = v; this.frac += RATE / sampleRate;
      this.energy += v * v;
      if (++this.count >= sampleRate * 0.04) {   // loudness 25 times a second, for his mouth
        this.port.postMessage({ level: Math.sqrt(this.energy / this.count) });
        this.energy = this.count = 0;
      }
    }
    return true;
  }
}
registerProcessor("player", Player);
