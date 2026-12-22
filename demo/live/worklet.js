// Mic capture: mono float32 at the AudioContext's native rate -> 16-bit PCM chunks of ~20 ms, posted to the page
// (which sends them to the server over the WebSocket). Nothing is stored.
class PcmSender extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = Math.round(sampleRate * 0.02);
    this.buf = new Int16Array(this.chunk);
    this.n = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const ch = input[0];
      for (let i = 0; i < ch.length; i++) {
        let s = ch[i];
        if (input.length > 1) s = 0.5 * (s + input[1][i]);
        s = s < -1 ? -1 : s > 1 ? 1 : s;
        this.buf[this.n++] = s < 0 ? s * 32768 : s * 32767;
        if (this.n === this.chunk) {
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Int16Array(this.chunk);
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("pcm-sender", PcmSender);
