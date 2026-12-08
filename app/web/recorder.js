/**
 * Meeting recorder controller.
 *
 * One AudioContext, one AudioWorkletNode with two inputs, one WebSocket.
 * See pcm-worklet.js for why both tracks must share a context.
 *
 * Reliability rules encoded here:
 *  - every packet carries a sequence number and is kept until the server acks it, so a
 *    dropped link resumes without duplication or gaps (the server writes at
 *    `44 + seq * 3200`, which makes replay idempotent);
 *  - the AudioContext is created and resumed inside the click handler and its state is
 *    asserted: a suspended context silently produces zeros, indistinguishable from a
 *    disconnected microphone;
 *  - what the microphone actually opened is reported (label + getSettings), because the
 *    dropdown and reality can disagree and that is the first thing to check when a level
 *    meter is dead;
 *  - a screen-wake lock is held, otherwise Windows blanks during a quiet meeting and
 *    drops the audio device;
 *  - the page never plays a sound: this capture includes system output, so a beep of
 *    ours would be recorded as if a remote participant had spoken.
 */

const PACKET_SIZE = 6408;
const RETAIN_PACKETS = 1200;        // ~2 minutes of replay buffer (~7.6 MB)
const HIGH_WATER = 512 * 1024;      // stop sending above this much unsent data
const OUT_RATE = 16000;

class MeetingRecorder {
  constructor() {
    this.ctx = null;
    this.node = null;
    this.ws = null;
    this.recordingId = null;
    this.resumeFrom = 0;
    this.ackedSeq = -1;
    this.pending = new Map();       // seq -> Uint8Array
    this.sources = {};
    this.analysers = {};
    this.streams = {};
    this.startedAt = 0;
    this.stopped = false;
    this.wakeLock = null;
    this._onVisible = null;
    this._reconnectDelay = 500;
    this._stats = { sent: 0, acked: 0, dropped: 0, reconnects: 0 };
    this.onEvent = () => {};
  }

  // ---------------------------------------------------------------- utilities
  static secureContextOk() {
    return !!(window.isSecureContext && navigator.mediaDevices
              && navigator.mediaDevices.getUserMedia);
  }

  /**
   * List physical input devices.
   *
   * Two things are deliberately excluded:
   *  - devices with an empty `deviceId` (the browser withholds identity until the origin
   *    has microphone permission, so every such entry would be an identical `value=""`
   *    option and selecting one would be a no-op);
   *  - the Chromium pseudo devices `"default"` and `"communications"`. Asking for
   *    `{exact:'default'}` binds to whatever *Windows* considers default and overrides the
   *    device the user picked in the browser's own settings -- the exact reason "I chose a
   *    microphone and got silence" happens. "Follow the browser default" is represented by
   *    an empty value instead, which omits `deviceId` entirely.
   */
  static async listMicrophones() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter(d => d.kind === 'audioinput')
      .filter(d => d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications')
      .map(d => ({ id: d.deviceId, label: d.label || '' }));
  }

  /**
   * Open a microphone stream. The single getUserMedia entry point, shared by the
   * self-test and the recorder so the two can never drift apart.
   *
   * `deviceId` omitted means "whatever the browser is configured to use", which is the
   * only setting that can never bind to the wrong physical device.
   */
  static async openMicrophone(deviceId, { onWarning } = {}) {
    const warn = typeof onWarning === 'function' ? onWarning : () => {};
    // Plain booleans, not `{exact:false}`: driver-level APOs and hardware DSP run below
    // WASAPI where Chromium cannot see them, so `exact:false` detects nothing -- it only
    // gives exotic devices a way to throw OverconstrainedError. describeMic() is the real
    // check for what the browser actually applied.
    const base = {
      channelCount: { ideal: 1 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    };
    // The chosen device is tried first and must never be silently swapped for the default
    // one: recording a different microphone than the user picked is worse than failing.
    const plan = deviceId
      ? [['选中设备', { audio: { ...base, deviceId: { exact: deviceId } }, video: false }],
         ['浏览器默认', { audio: base, video: false }]]
      : [['浏览器默认', { audio: base, video: false }]];

    const problems = [];
    for (let i = 0; i < plan.length; i++) {
      const [label, constraints] = plan[i];
      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (i > 0) warn(`选中的麦克风打不开，已改用浏览器默认设备（${problems.join('；')}）`);
        return stream;
      } catch (e) {
        const name = e.name || '';
        const detail = `${name} ${e.message}`;
        // A refusal is a decision and a busy device must be freed by the user; neither is
        // improved by retrying, and silently opening another mic would hide the problem.
        if (!/NotFound|Overconstrained/i.test(detail)) throw e;
        problems.push(`${label} ${name}`);
      }
    }
    throw new Error(`无法打开麦克风：${problems.join('；')}。请检查设备连接与浏览器麦克风权限。`);
  }

  /** What the browser actually applied, as reported by getSettings(). */
  static describeMic(stream) {
    const track = stream.getAudioTracks()[0];
    const st = (track && track.getSettings) ? track.getSettings() : {};
    const forced = [];
    if (st.echoCancellation === true) forced.push('回声消除');
    if (st.noiseSuppression === true) forced.push('降噪');
    if (st.autoGainControl === true) forced.push('自动增益');
    if (st.sampleRate && st.sampleRate < 16000) {
      forced.push(`采样率过低(${st.sampleRate}Hz，疑为蓝牙HFP)`);
    }
    return {
      label: (track && track.label) || '(未命名设备)',
      deviceId: st.deviceId || '',
      sampleRate: st.sampleRate || null,
      channelCount: st.channelCount || null,
      forced,
    };
  }

  /** Ask for access once, then release: this is what unlocks real device ids. */
  static async requestPermission(deviceId) {
    const stream = await MeetingRecorder.openMicrophone(deviceId);
    const info = MeetingRecorder.describeMic(stream);
    stream.getTracks().forEach((t) => { try { t.stop(); } catch (_) {} });
    return info;
  }

  _emit(type, payload) { try { this.onEvent(type, payload); } catch (_) {} }

  /** Create the AudioContext (once) and force it out of "suspended". */
  async _openAudio() {
    // Reuse an existing context: creating a new one whenever the current is merely
    // suspended would leak a whole audio graph on every retry.
    if (!this.ctx || this.ctx.state === 'closed') {
      try {
        this.ctx = new (window.AudioContext || window.webkitAudioContext)({
          sampleRate: 16000, latencyHint: 'interactive',
        });
      } catch (e) {
        // Some platforms reject an explicit rate; keep the reason for the error message.
        this._audioInitError = e;
        this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      }
    }
    if (this.ctx.state !== 'running') {
      try { await this.ctx.resume(); } catch (e) { this._resumeError = e; }
    }
    if (this.ctx.state !== 'running') {
      const why = this._resumeError
        ? `（${this._resumeError.name}: ${this._resumeError.message}）` : '';
      throw new Error(
        `音频引擎没有启动（状态：${this.ctx.state}）${why}。请再点一次按钮；` +
        `若仍失败，检查该标签页是否被静音，或浏览器是否禁用了音频播放。`);
    }
    this._emit('audio-state', this.ctx.state);
  }

  // ------------------------------------------------------------------- start
  async start({ recordingId, deviceId, captureSystem, serverBase }) {
    if (!MeetingRecorder.secureContextOk()) {
      throw new Error('当前页面不是安全上下文（需要 HTTPS 或 localhost），浏览器禁止采集音频');
    }
    this.stopped = false;
    this.recordingId = recordingId;
    this.startedAt = Date.now();

    // Must run first, still inside the click gesture.
    await this._openAudio();

    const info = await fetch('/v1/recordings', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: recordingId }),
    }).then(r => r.json());
    this.resumeFrom = (info.acked_seq ?? -1) + 1;
    this.freeMinutes = info.free_disk_minutes ?? null;
    if (this.freeMinutes !== null && this.freeMinutes < 90) {
      this._emit('warning',
        `服务器剩余空间只够录约 ${this.freeMinutes} 分钟，请先清理旧录音，否则长会可能中断。`);
    }

    const base = (serverBase || window.location.origin).replace(/^http/, 'ws');
    const rate = this.ctx.sampleRate;

    await this.ctx.audioWorklet.addModule('/ui/pcm-worklet.js');
    this.node = new AudioWorkletNode(this.ctx, 'dual-capture', {
      numberOfInputs: 2,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { inputRate: rate },
    });
    // Keep the graph pulling, never monitor: monitoring would feed back into the
    // system-audio capture.
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    this.node.connect(mute).connect(this.ctx.destination);
    this.node.port.onmessage = (e) => {
      if (e.data && e.data.type === 'packet') this._onPacket(e.data.packet);
    };
    if (this.resumeFrom > 0) {
      this.node.port.postMessage({ type: 'reset_seq', seq: this.resumeFrom });
    }

    const micStream = await MeetingRecorder.openMicrophone(deviceId, {
      onWarning: (msg) => this._emit('warning', msg),
    });
    this.streams.mic = micStream;
    this._attach('mic', micStream, 0);

    const micInfo = MeetingRecorder.describeMic(micStream);
    this._emit('mic-device', micInfo);
    if (micInfo.forced.length) {
      this._emit('warning',
        `麦克风仍启用了 ${micInfo.forced.join('、')}：浏览器或声卡驱动覆盖了设置，` +
        `会削弱说话人识别。请关闭 Windows「音频增强」与会议软件的麦克风自动调整。`);
    }

    await this._connectWs(base);

    if (captureSystem) await this.attachSystemAudio();

    await this._requestWakeLock();
    this._lastAck = -1;
    this._lastAckAt = Date.now();
    this._timer = setInterval(() => {
      const st = this.stats();
      this._emit('tick', st);
      // Silence watchdog: nothing reaching the disk for 12 s means the socket is wedged
      // even though it still looks open.
      if (st.seq !== this._lastAck) {
        this._lastAck = st.seq;
        this._lastAckAt = Date.now();
      } else if (Date.now() - this._lastAckAt > 12000) {
        this._emit('warning',
          '已超过 12 秒没有数据写入磁盘，请检查网络；录音仍在本地缓存，恢复后会自动补传。');
        this._lastAckAt = Date.now();
      }
    }, 1000);

    this.resamplePath = (rate === OUT_RATE)
      ? 'browser (16 kHz context)' : `worklet polyphase (${rate} Hz)`;
    this._emit('state', 'recording');
    this._emit('info', `重采样：${this.resamplePath}`);
    return { sampleRate: rate, resumeFrom: this.resumeFrom, resamplePath: this.resamplePath };
  }

  _attach(name, stream, inputIndex) {
    const src = this.ctx.createMediaStreamSource(stream);
    src.connect(this.node, 0, inputIndex);
    this.sources[name] = src;

    const an = this.ctx.createAnalyser();
    an.fftSize = 512;
    src.connect(an);
    this.analysers[name] = an;

    const track = stream.getAudioTracks()[0];
    if (track) track.addEventListener('ended', () => this._emit('track-ended', name));
  }

  async attachSystemAudio() {
    let stream;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        // video is mandatory: audio-only display capture is rejected outright. Keep it
        // minimal; it exists only as the ticket to obtain the audio track.
        video: { width: { max: 320 }, height: { max: 240 }, frameRate: { max: 1 } },
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          suppressLocalAudioPlayback: false,
        },
        displaySurface: 'monitor',
        systemAudio: 'include',
        monitorTypeSurfaces: 'include',
        selfBrowserSurface: 'exclude',
        surfaceSwitching: 'exclude',
      });
    } catch (e) {
      this._emit('warning', `未开启系统声音录制：${e.message}`);
      return false;
    }

    const audioTracks = stream.getAudioTracks();
    if (audioTracks.length === 0) {
      stream.getTracks().forEach(t => { try { t.stop(); } catch (_) {} });
      this._emit('warning',
        '没拿到系统声音。Windows 上必须选「整个屏幕」并在弹窗左下角勾选「同时共享系统音频」——' +
        '选「窗口」是没有这个选项的。远端参会人的声音将不会被录到。');
      return false;
    }

    // Never stop the video track: on Windows Chrome that tears down the whole share
    // session, and the audio with it. At 1 fps / 320x240 it costs almost nothing.
    this.streams.system = stream;
    this._attach('system', new MediaStream([audioTracks[0]]), 1);
    audioTracks[0].addEventListener('ended', () => {
      this._emit('warning', '系统声音共享已结束，后半场远端发言不会被录到（本地麦克风仍在录）。');
    });
    this._emit('system-attached', true);
    return true;
  }

  // --------------------------------------------------------------- transport
  async _connectWs(base) {
    const token = localStorage.getItem('meeting_api_token') || '';
    const url = `${base}/ws/record/${this.recordingId}/dual` + (token ? `?token=${encodeURIComponent(token)}` : '');
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('WebSocket 连接超时')), 8000);
      ws.onopen = () => { clearTimeout(t); resolve(); };
      ws.onerror = () => { clearTimeout(t); reject(new Error('WebSocket 连接失败')); };
    });

    ws.onmessage = (ev) => {
      if (typeof ev.data !== 'string') return;
      let msg;
      try { msg = JSON.parse(ev.data); } catch (_) { return; }
      if (typeof msg.acked_seq === 'number' && msg.acked_seq > this.ackedSeq) this._ack(msg.acked_seq);
      if (typeof msg.ack === 'number') this._ack(msg.ack);
      if (msg.status === 'flushed') this._emit('flushed', msg);
    };

    ws.onclose = () => {
      if (this.stopped) return;
      this._emit('warning', '与服务器的连接断开，正在重连（已录内容不会丢）');
      this._scheduleReconnect(base);
    };

    // Anything still un-acked is unknown to the server; resend it so a reconnect resumes
    // exactly where the disk left off.
    if (this.pending.size) this._replay();
  }

  _scheduleReconnect(base) {
    const delay = this._reconnectDelay;
    this._reconnectDelay = Math.min(this._reconnectDelay * 2, 5000);
    setTimeout(async () => {
      if (this.stopped) return;
      try {
        this._stats.reconnects += 1;
        await this._connectWs(base);
        this._replay();
        this._reconnectDelay = 500;
        this._emit('state', 'recording');
      } catch (_) {
        this._scheduleReconnect(base);
      }
    }, delay);
  }

  _replay() {
    if (!this.ws || this.ws.readyState !== WS_OPEN()) return;
    const missing = [...this.pending.entries()].sort((a, b) => a[0] - b[0]);
    for (const [, bytes] of missing) {
      try { this.ws.send(bytes); this._stats.sent += 1; } catch (_) { break; }
    }
    this._emit('replay', missing.length);
  }

  _onPacket(packet) {
    if (!packet || packet.byteLength !== PACKET_SIZE) return;
    const seq = new DataView(packet.buffer, packet.byteOffset).getUint32(2, true);
    if (seq <= this.ackedSeq) return;            // already persisted server-side

    this.pending.set(seq, packet);
    if (this.pending.size > RETAIN_PACKETS) {
      // Drop the oldest un-acked packet: unbounded history would grow the tab until it
      // dies, and if the server is that far behind the audio is gone anyway.
      const oldest = Math.min(...this.pending.keys());
      this.pending.delete(oldest);
      this._stats.dropped += 1;
    }

    const ws = this.ws;
    if (!ws || ws.readyState !== WS_OPEN()) return;
    if (ws.bufferedAmount > HIGH_WATER) return;  // let the socket drain; replay covers it
    try { ws.send(packet); this._stats.sent += 1; } catch (_) { /* replay retries */ }
  }

  _ack(seq) {
    this.ackedSeq = Math.max(this.ackedSeq, seq);
    for (const k of [...this.pending.keys()]) if (k <= this.ackedSeq) this.pending.delete(k);
    this._stats.acked = this.ackedSeq + 1;
  }

  // --------------------------------------------------------------- wake lock
  async _requestWakeLock() {
    try {
      if ('wakeLock' in navigator) {
        this.wakeLock = await navigator.wakeLock.request('screen');
        this.wakeLock.addEventListener('release', () => { this.wakeLock = null; });
      }
    } catch (_) { /* not fatal: just risk the machine sleeping */ }
    // Register once. This method runs again every time the tab becomes visible, so adding
    // the listener unconditionally leaked one per foreground switch and stop() could no
    // longer remove them all.
    if (!this._onVisible) {
      this._onVisible = async () => {
        if (document.visibilityState === 'visible' && !this.wakeLock && !this.stopped) {
          await this._requestWakeLock();
        }
      };
      document.addEventListener('visibilitychange', this._onVisible);
    }
  }

  // ------------------------------------------------------------------ status
  stats() {
    const levels = {};
    for (const [name, an] of Object.entries(this.analysers)) {
      const buf = new Float32Array(an.fftSize);
      an.getFloatTimeDomainData(buf);
      let peak = 0, sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = Math.abs(buf[i]);
        if (v > peak) peak = v;
        sum += buf[i] * buf[i];
      }
      levels[name] = { peak, rms: Math.sqrt(sum / buf.length) };
    }
    return {
      elapsed: Math.floor((Date.now() - this.startedAt) / 1000),
      recordedSec: (this.ackedSeq + 1) * 0.1,
      seq: this.ackedSeq,
      pending: this.pending.size,
      levels,
      ...this._stats,
    };
  }

  async stop() {
    this.stopped = true;
    if (this._timer) clearInterval(this._timer);
    if (this._onVisible) {
      document.removeEventListener('visibilitychange', this._onVisible);
      this._onVisible = null;
    }

    // Replay anything un-acked, ask the server to flush the WAV headers, give the tail a
    // moment to land, then close.
    try {
      if (this.ws && this.ws.readyState === WS_OPEN()) {
        this._replay();
        await new Promise(r => setTimeout(r, 300));
        this.ws.send(JSON.stringify({ action: 'flush_request' }));
        this.ws.send(JSON.stringify({ action: 'finish' }));
        await new Promise(r => setTimeout(r, 500));
      }
    } catch (_) {}

    // A short tail is normal (last partial frame); a real gap must be reported now, not
    // after the transcript looks truncated.
    if (this.pending.size > 0) {
      this._emit('warning',
        `停止时仍有 ${this.pending.size} 个数据包（约 ${(this.pending.size * 0.1).toFixed(1)} 秒）` +
        `未确认入库，这部分可能丢失。请把这条提示告诉管理员。`);
    }

    if (this.node) { try { this.node.port.postMessage({ type: 'stop' }); } catch (_) {} }
    for (const s of Object.values(this.streams)) {
      s.getTracks().forEach(t => { try { t.stop(); } catch (_) {} });
    }
    if (this.ws) { try { this.ws.close(); } catch (_) {} }
    if (this.ctx) { try { await this.ctx.close(); } catch (_) {} }
    if (this.wakeLock) { try { await this.wakeLock.release(); } catch (_) {} }
    this.node = null; this.ctx = null; this.ws = null; this.analysers = {};
    this._emit('state', 'stopped');
    return { recordedSec: (this.ackedSeq + 1) * 0.1, ...this._stats };
  }
}

/** WebSocket.OPEN, tolerant of stubbed environments. */
function WS_OPEN() {
  return (typeof WebSocket !== 'undefined' && typeof WebSocket.OPEN === 'number')
    ? WebSocket.OPEN : 1;
}

window.MeetingRecorder = MeetingRecorder;
