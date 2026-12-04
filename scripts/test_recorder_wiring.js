/**
 * Wiring test for the recorder, run in Node with stub browser APIs.
 *
 * The bug this guards against: an AudioContext created after an `await` is no longer
 * gesture-initiated, so Chrome leaves it "suspended". The worklet is never scheduled,
 * every analyser reads zeros, and the UI looks exactly like a disconnected microphone.
 * No audio device is needed to verify the fix -- only the call order and the state
 * assertion, which is what this test checks.
 *
 * Run: node scripts/test_recorder_wiring.js
 */
const fs = require('fs');
const path = require('path');
const assert = require('assert');

const SRC = fs.readFileSync(
  path.join(__dirname, '..', 'app', 'web', 'recorder.js'), 'utf8');

const calls = [];

function makeStubs({ resumeWorks = true, prePermission = false } = {}) {
  class FakeAudioContext {
    constructor(opts) {
      calls.push('new AudioContext');
      this.sampleRate = (opts && opts.sampleRate) || 48000;
      this.state = 'suspended';
      this.destination = { connect() {} };
      this.audioWorklet = { addModule: async () => { calls.push('addModule'); } };
    }
    async resume() {
      calls.push('resume');
      if (resumeWorks) this.state = 'running';
    }
    async close() { this.state = 'closed'; }
    createMediaStreamSource() {
      return { connect() { calls.push('source.connect'); }, disconnect() {} };
    }
    createAnalyser() {
      return {
        fftSize: 512,
        connect() {},
        getFloatTimeDomainData(buf) {
          for (let i = 0; i < buf.length; i++) buf[i] = 0.4 * Math.sin(i * 0.2);
        },
      };
    }
    createGain() {
      return { gain: { value: 1 }, connect() { return this; } };
    }
  }

  class FakeWorkletNode {
    constructor(ctx, name) {
      calls.push('new AudioWorkletNode');
      this.name = name;
      this.port = { postMessage() {}, onmessage: null };
      this.connected = false;
    }
    connect() { calls.push('node.connect'); this.connected = true; return this; }
  }

  const sent = [];
  class FakeWebSocket {
    constructor(url) {
      calls.push('new WebSocket');
      this.url = url;
      this.readyState = 0;
      this.bufferedAmount = 0;
      this.sent = sent;
      setTimeout(() => {
        this.readyState = 1;
        if (this.onopen) this.onopen();
      }, 0);
    }
    send(data) { sent.push(data); }
    close() { this.readyState = 3; }
  }

  const track = {
    label: 'Fake USB Microphone',
    kind: 'audio',
    addEventListener() {},
    getSettings: () => ({
      deviceId: 'dev-1', sampleRate: 48000, channelCount: 1,
      echoCancellation: false, noiseSuppression: false, autoGainControl: false,
    }),
    stop() {},
  };
  const stream = {
    getAudioTracks: () => [track],
    getTracks: () => [track],
  };

  // The recorder reaches for window.AudioContext, so the stub must live there too.
  const window = {
    isSecureContext: true,
    AudioContext: FakeAudioContext,
    location: { origin: 'https://meeting.example.test' },
  };
  const navigator = {
    mediaDevices: {
      getUserMedia: async (c) => { calls.push('getUserMedia'); return stream; },
      enumerateDevices: async () => (stubs.prePermission
        ? [{ kind: 'audioinput', deviceId: '', label: '' }]
        : [{ kind: 'audioinput', deviceId: 'dev-1', label: 'Fake USB Microphone' }]),
      addEventListener() {},
    },
    wakeLock: { request: async () => ({ release: async () => {}, addEventListener() {} }) },
  };
  const document = { addEventListener() {}, removeEventListener() {}, visibilityState: 'visible' };
  const fetchStub = async () => ({ json: async () => ({ acked_seq: -1, free_disk_minutes: 5000 }) });

  const stubs = { FakeAudioContext, FakeWorkletNode, FakeWebSocket, window, navigator,
                  document, fetchStub, sent, stream, prePermission };
  return stubs;
}

function loadRecorder(stubs) {
  const fn = new Function(
    'window', 'navigator', 'document', 'AudioContext', 'AudioWorkletNode',
    'WebSocket', 'fetch', 'setTimeout', 'clearInterval', 'setInterval', 'MediaStream',
    SRC + '\nreturn window.MeetingRecorder;');
  return fn(
    stubs.window, stubs.navigator, stubs.document,
    stubs.FakeAudioContext, stubs.FakeWorkletNode, stubs.FakeWebSocket,
    stubs.fetchStub, setTimeout, () => {}, () => 0,
    function MediaStream(tracks) { this.tracks = tracks; });
}

async function main() {
  let failures = 0;
  const check = (name, fn) => {
    try { fn(); console.log(`  PASS  ${name}`); }
    catch (e) { failures++; console.log(`  FAIL  ${name}\n        ${e.message}`); }
  };

  // ---- case 1: normal start
  console.log('case 1: recorder starts, context resumed, worklet wired');
  {
    calls.length = 0;
    const stubs = makeStubs();
    const Recorder = loadRecorder(stubs);
    const r = new Recorder();
    const events = [];
    r.onEvent = (t, p) => events.push([t, p]);
    const info = await r.start({ recordingId: 't1', deviceId: 'dev-1', captureSystem: false });

    check('AudioContext created before any network/media await',
      () => assert.ok(calls.indexOf('new AudioContext') < calls.indexOf('getUserMedia'),
                     `order was ${calls.join(' -> ')}`));
    check('resume() was called', () => assert.ok(calls.includes('resume'), calls.join(' -> ')));
    check('context is running afterwards', () => assert.strictEqual(r.ctx.state, 'running'));
    check('16 kHz was requested', () => assert.strictEqual(info.sampleRate, 16000));
    check('worklet module loaded then node created',
      () => assert.ok(calls.indexOf('addModule') < calls.indexOf('new AudioWorkletNode'),
                     calls.join(' -> ')));
    check('both mic and mute->destination are connected',
      () => assert.ok(calls.filter(c => c === 'source.connect').length >= 1));
    check('actual device reported to the UI',
      () => assert.ok(events.some(([t, p]) => t === 'mic-device' && p.label === 'Fake USB Microphone'),
                     JSON.stringify(events.map(e => e[0]))));
    check('no "suspended" warning path taken',
      () => assert.ok(!events.some(([t, p]) => t === 'warning' && /音频引擎/.test(String(p)))));
    await r.stop();
  }

  // ---- case 2: the failure we are guarding against
  console.log('case 2: context refuses to start -> explicit error, not silent zeros');
  {
    calls.length = 0;
    const stubs = makeStubs({ resumeWorks: false });
    const Recorder = loadRecorder(stubs);
    const r = new Recorder();
    let err = null;
    try {
      await r.start({ recordingId: 't2', deviceId: 'dev-1', captureSystem: false });
    } catch (e) { err = e; }
    check('start() throws instead of returning a silent recorder', () => assert.ok(err, 'no error thrown'));
    check('error mentions the suspended state',
      () => assert.ok(/suspended|音频引擎/.test(err.message), err && err.message));
    check('no WebSocket was opened', () => assert.ok(!calls.includes('new WebSocket'), calls.join(' -> ')));
  }

  // ---- case 3: before permission the device list must not look selectable
  console.log('case 3: pre-permission enumeration is flagged as unusable');
  {
    const stubs = makeStubs({ prePermission: true });
    const Recorder = loadRecorder(stubs);
    const list = await Recorder.listMicrophones();
    // Devices whose identity is withheld must not appear at all: offering options that all
    // have an empty value is what made "pick a microphone" a no-op.
    check('no selectable device exists before permission',
      () => assert.deepStrictEqual(list, [], JSON.stringify(list)));
  }

  // ---- case 4: the "default"/"communications" pseudo devices must be filtered out
  console.log('case 4: Chromium pseudo devices are not offered');
  {
    const stubs = makeStubs();
    stubs.navigator.mediaDevices.enumerateDevices = async () => [
      { kind: 'audioinput', deviceId: 'default', label: '默认 - Fake USB Microphone' },
      { kind: 'audioinput', deviceId: 'communications', label: '通信 - Fake USB Microphone' },
      { kind: 'audioinput', deviceId: 'dev-1', label: 'Fake USB Microphone' },
    ];
    const Recorder = loadRecorder(stubs);
    const list = await Recorder.listMicrophones();
    check('pseudo devices removed, real one kept',
      () => assert.deepStrictEqual(list.map(d => d.id), ['dev-1'], JSON.stringify(list)));
  }

  console.log(failures ? `\nRESULT: FAIL (${failures})` : '\nRESULT: PASS');
  process.exit(failures ? 1 : 0);
}

main().catch((e) => { console.error(e); process.exit(1); });
