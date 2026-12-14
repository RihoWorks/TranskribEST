// Audio capture worklet: downmixes tab audio to mono and forwards fixed-size
// frames to the offscreen document. Runs on the audio rendering thread, so it
// stays allocation-light and batches samples before each postMessage.
//
// This is a standalone classic worklet module (no imports) loaded via
// audioWorklet.addModule(), so it is intentionally kept out of the TS build.
class AudioCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const bufferSize = options && options.processorOptions && options.processorOptions.bufferSize;
    this.bufferSize = typeof bufferSize === "number" && bufferSize > 0 ? bufferSize : 4096;
    this.buffer = new Float32Array(this.bufferSize);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const channelCount = input.length;
    const frameCount = input[0].length;

    for (let index = 0; index < frameCount; index += 1) {
      let sample = 0;
      for (let channel = 0; channel < channelCount; channel += 1) {
        sample += input[channel][index];
      }

      this.buffer[this.offset] = sample / channelCount;
      this.offset += 1;

      if (this.offset === this.bufferSize) {
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Float32Array(this.bufferSize);
        this.offset = 0;
      }
    }

    return true;
  }
}

registerProcessor("audio-capture-processor", AudioCaptureProcessor);
