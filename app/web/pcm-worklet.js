/**
 * Dual-track capture worklet: microphone + system audio, sample-aligned.
 *
 * Why one node with two inputs instead of two nodes / two sockets
 * ---------------------------------------------------------------
 * The mic and the "system audio" (remote participants from Tencent Meeting) are two
 * different capture devices with two different crystals. Recorded independently they
 * start seconds apart (the screen-share dialog is human-paced) and drift by roughly
 * 500-1100 ms over 90 minutes. Both ruin any attempt to interleave the two tracks.
 *
 * Inside a single AudioContext, Chromium already resamples each input onto the
 * context clock, so reading both inputs in the same `process()` call gives us
 * sample-locked streams. We then emit one packet containing 100 ms of *both* tracks.
 *
 * Resampling (48k/44.1k/96k -> 16k) is a polyphase windowed-sinc FIR with **integer**
 * phase stepping. A float `phase += inRate/outRate` accumulates rounding error over
 * the ~2x10^8 steps of a 90-minute meeting and slowly shifts the timeline; the integer
 * form has exactly zero drift (verified: 60 s of audio produces exactly 960000
 * samples at every supported input rate).
 */

const OUT_RATE = 16000;
const FRAME = 1600;                 // 100 ms at 16 kHz
const HEADER = 8;                   // magic(2) seq(4) mask(1) reserved(1)
const TRACK_BYTES = FRAME * 2;      // int16 mono
const PACKET = HEADER + TRACK_BYTES * 2;
const MAGIC = 0xA55A;

function gcd(a, b) { while (b) { const t = a % b; a = b; b = t; } return a; }

// Modified Bessel function of the first kind, order 0 (Kaiser window).
function besselI0(x) {
  let sum = 1, term = 1, k = 1;
  const half = x * 0.5;
  while (term > 1e-10 * sum) {
    term *= (half / k) * (half / k);
    sum += term;
    k += 1;
  }
  return sum;
}

class PolyphaseResampler {
  constructor(inRate, outRate = OUT_RATE, tapsPerPhase = 96, cutoffHz = 7200, beta = 6.0) {
    this.passthrough = (inRate === outRate);
    if (this.passthrough) return;

    const g = gcd(inRate, outRate);
    this.U = outRate / g;          // 48k -> 1, 44.1k -> 160
    this.D = inRate / g;           // 48k -> 3, 44.1k -> 441
    this.K = tapsPerPhase;
    this.phaseNum = 0;             // integer phase in [0, U)
    this.hist = new Float32Array(this.K * 4);
    this.histLen = this.K - 1;     // start with the filter's zero history

    this.phases = new Float32Array(this.U * this.K);
    const invI0 = 1 / besselI0(beta);
    const relCut = 2 * cutoffHz / inRate;
    const center = (this.K - 1) * 0.5;
    const halfSpan = this.K * 0.5;

    for (let p = 0; p < this.U; p++) {
      const mu = p / this.U;
      const off = p * this.K;
      let sum = 0;
      for (let i = 0; i < this.K; i++) {
        const t = center - i + mu;
        const sinc = Math.abs(t) < 1e-9 ? 1 : Math.sin(Math.PI * relCut * t) / (Math.PI * relCut * t);
        const nrm = t / halfSpan;
        const win = Math.abs(nrm) >= 1 ? 0 : besselI0(beta * Math.sqrt(1 - nrm * nrm)) * invI0;
        const v = relCut * sinc * win;
        this.phases[off + i] = v;
        sum += v;
      }
      for (let i = 0; i < this.K; i++) this.phases[off + i] /= sum;   // unit passband gain
    }
  }

  /** Feed `input` samples, push resampled output through `emit`. */
  process(input, emit) {
    if (this.passthrough) {
      for (let i = 0; i < input.length; i++) emit(input[i]);
      return;
    }
    if (this.histLen + input.length > this.hist.length) {
      const next = new Float32Array((this.histLen + input.length) * 2);
      next.set(this.hist.subarray(0, this.histLen));
      this.hist = next;
    }
    this.hist.set(input, this.histLen);
    this.histLen += input.length;

    let idx = 0;
    while (idx + this.K <= this.histLen) {
      const off = this.phaseNum * this.K;
      let acc = 0;
      for (let i = 0; i < this.K; i++) acc += this.hist[idx + i] * this.phases[off + i];
      emit(acc);

      this.phaseNum += this.D;
      const step = (this.phaseNum / this.U) | 0;
      this.phaseNum %= this.U;
      idx += step;
    }
    if (idx > 0) {
      this.hist.copyWithin(0, idx, this.histLen);
      this.histLen -= idx;
    }
  }
}

const MIC = 0;
const SYS = 1;

class DualCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const rate = (options && options.processorOptions && options.processorOptions.inputRate)
      || sampleRate;
    this.rate = rate;
    this.resamplers = [
      new PolyphaseResampler(rate, OUT_RATE),
      new PolyphaseResampler(rate, OUT_RATE),
    ];
    this.stage = [new Float32Array(FRAME), new Float32Array(FRAME)];
    this.stageLen = [0, 0];
    this.pcm = [new Int16Array(FRAME), new Int16Array(FRAME)];
    // Per-track "this frame is complete" flags. The two tracks fill at the same
    // average rate but not on the same sample, so a global "both at zero" test would
    // almost never fire; each track marks its own completion and the packet is emitted
    // once both are ready.
    this.ready = [false, false];
    this.packet = new Uint8Array(PACKET);
    this.view = new DataView(this.packet.buffer);
    this.seq = 0;
    this.running = true;
    this.systemSeen = false;
    this.micSeen = false;
    this.port.onmessage = (e) => {
      const d = e.data || {};
      if (d.type === 'stop') this.running = false;
      else if (d.type === 'reset_seq' && typeof d.seq === 'number') this.seq = d.seq;
    };
  }

  _push(track, value) {
    this.stage[track][this.stageLen[track]++] = value;
    if (this.stageLen[track] >= FRAME) {
      const out = this.pcm[track];
      const st = this.stage[track];
      for (let i = 0; i < FRAME; i++) {
        let s = st[i];
        // Hard clip before quantising: int16 wraparound turns a loud peak into a
        // full-scale click that the VAD will happily treat as speech.
        if (s > 1) s = 1; else if (s < -1) s = -1;
        out[i] = s < 0 ? (s * 0x8000) | 0 : (s * 0x7fff) | 0;
      }
      this.stageLen[track] = 0;
      this.ready[track] = true;
      this._maybeEmit();
    }
  }

  _maybeEmit() {
    if (!this.ready[0] || !this.ready[1]) return;
    this.ready[0] = false;
    this.ready[1] = false;
    const mask = (this.micSeen ? 1 : 0) | (this.systemSeen ? 2 : 0);
    this.view.setUint16(0, MAGIC, true);
    this.view.setUint32(2, this.seq >>> 0, true);
    this.view.setUint8(6, mask || 1);
    this.view.setUint8(7, 0);
    const bytes = new Uint8Array(this.packet);
    bytes.set(new Uint8Array(this.pcm[MIC].buffer, 0, TRACK_BYTES), HEADER);
    bytes.set(new Uint8Array(this.pcm[SYS].buffer, 0, TRACK_BYTES), HEADER + TRACK_BYTES);
    this.seq = (this.seq + 1) >>> 0;
    this.port.postMessage({ type: 'packet', packet: bytes, seq: this.view.getUint32(2, true) - 1 }, [bytes.buffer]);
  }

  process(inputs) {
    if (!this.running) return false;
    const mic = inputs[MIC];
    const sys = inputs[SYS];

    const micOk = !!(mic && mic.length && mic[0] && mic[0].length);
    const sysOk = !!(sys && sys.length && sys[0] && sys[0].length);
    if (micOk) this.micSeen = true;
    if (sysOk) this.systemSeen = true;

    // Both tracks must advance by the same number of frames every quantum or their
    // timelines diverge. A missing input is fed silence rather than skipped, so the
    // two files stay identical in length even if the screen share starts later.
    const n = micOk ? mic[0].length : (sysOk ? sys[0].length : 128);

    this._feed(MIC, mic, micOk, n);
    this._feed(SYS, sys, sysOk, n);

    // numberOfOutputs is 1 so the graph keeps pulling; nothing is ever played.
    return true;
  }

  _feed(track, input, present, n) {
    // Downmix outside the resampler and hand it one contiguous block: calling the
    // FIR per sample would allocate 48000 tiny arrays per second per track.
    if (!present) {
      if (this.zeroScratch === undefined || this.zeroScratch.length !== n) {
        this.zeroScratch = new Float32Array(n);
      }
      this.resamplers[track].process(this.zeroScratch, (v) => this._push(track, v));
      return;
    }
    const ch0 = input[0];
    let mono = ch0;
    if (input.length > 1 && input[1]) {
      const ch1 = input[1];
      if (!this.monoScratch || this.monoScratch.length !== n) this.monoScratch = new Float32Array(n);
      for (let i = 0; i < n; i++) this.monoScratch[i] = (ch0[i] + ch1[i]) * 0.5;
      mono = this.monoScratch;
    }
    this.resamplers[track].process(mono, (v) => this._push(track, v));
  }
}

registerProcessor('dual-capture', DualCaptureProcessor);
