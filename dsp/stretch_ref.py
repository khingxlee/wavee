"""Reference implementation of the Wave tempo / pitch engine v2:
phase vocoder (identity phase locking, stereo-coherent) for tempo + gliding cubic resampler for pitch.
The Kotlin Stretcher is a line-by-line port of this file."""
import math
import numpy as np

class Stretcher:
    def __init__(self, fs, nc, N=None):
        self.fs = fs; self.nc = nc
        if N is None:
            N = 1024
            while N < 0.05 * fs: N *= 2          # 44.1k/48k -> 4096? (0.05*44100=2205 -> 4096)
        self.N = N; self.Hs = N // 4; self.H = N // 2
        i = np.arange(N)
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * i / N)
        self.norm = 1.0 / (1.5)                    # sum of Hann^2 at 75 % overlap
        self.omega = 2 * np.pi * np.arange(self.H + 1) / N
        self.tau = 0.07
        self.aF = 1 - math.exp(-(self.Hs / fs) / self.tau)
        self.aP = 1 - math.exp(-1.0 / (self.tau * fs))
        self.speed_t = 1.0; self.pitch_t = 1.0
        self.reset()

    def reset(self):
        nc, N, Hs = self.nc, self.N, self.Hs
        self.x = np.zeros((nc, 0)); self.x_base = 0
        self.a = 0.0; self.k = 0; self.prev_s = 0
        self.acc = np.zeros((nc, N))
        self.prev_pa = np.zeros(self.H + 1); self.prev_ps = np.zeros(self.H + 1)
        self.s1 = np.zeros((nc, 0)); self.s1_base = 0
        self.frame_in = []; self.frame_base = 0
        self.rp = 0.0
        self.speed_c = self.speed_t; self.pitch_c = self.pitch_t; self.P = self.pitch_t
        self.out_total = 0; self.cps = []; self.started = False
        self.pre = 3                                  # pre-roll frames (their output is thrown away)
        self.a = -float(self.pre * Hs)

    def set_targets(self, speed, pitch):
        self.speed_t = float(speed); self.pitch_t = float(pitch)
        if not self.started:
            self.speed_c = self.speed_t; self.pitch_c = self.pitch_t; self.P = self.pitch_t

    def _frame(self, s):
        N = self.N; out = np.zeros((self.nc, N)); lo = s - self.x_base
        a0 = max(0, -lo); b0 = min(N, self.x.shape[1] - lo)
        if b0 > a0: out[:, a0:b0] = self.x[:, lo + a0: lo + b0]
        return out * self.win

    def _process_frames(self):
        N, Hs, H = self.N, self.Hs, self.H
        while True:
            in_end = self.x_base + self.x.shape[1]
            s = int(round(self.a))
            if in_end < s + N: break
            idx = self.k                       # 0-based including pre-roll
            if idx > 0:
                self.speed_c += (self.speed_t - self.speed_c) * self.aF
                self.pitch_c += (self.pitch_t - self.pitch_c) * self.aF
            T = self.speed_c / max(self.P, 1e-3)
            fr = self._frame(s)
            X = np.fft.rfft(fr, axis=1)                          # (nc, H+1)
            Xm = X.mean(axis=0)
            mag = np.abs(Xm); pa = np.angle(Xm)
            if idx <= self.pre:
                ps = pa.copy()
            else:
                da = max(1, s - self.prev_s)
                if da <= 0.8 * N:
                    dph = pa - self.prev_pa - self.omega * da
                    dph -= 2 * np.pi * np.round(dph / (2 * np.pi))
                    inst = self.omega + dph / da
                else:
                    inst = self.omega
                prop = self.prev_ps + inst * Hs
                # identity phase locking
                m = mag
                pk = np.zeros(H + 1, bool)
                pk[2:-2] = (m[2:-2] > m[1:-3]) & (m[2:-2] > m[3:-1]) & (m[2:-2] >= m[:-4]) & (m[2:-2] >= m[4:])
                peaks = np.nonzero(pk)[0]
                if len(peaks) == 0:
                    ps = prop
                else:
                    bounds = (peaks[:-1] + peaks[1:]) // 2 + 1      # region start of each next peak
                    reg = np.searchsorted(bounds, np.arange(H + 1), side='right')   # 0..len(peaks)-1
                    p = peaks[reg]
                    ps = prop[p] + (pa - pa[p])
            delta = ps - pa
            rot = np.exp(1j * delta); rot[0] = 1; rot[H] = 1
            Y = X * rot[None, :]
            y = np.fft.irfft(Y, N, axis=1) * self.win * self.norm
            self.acc += y
            if idx >= self.pre:
                self.s1 = np.concatenate([self.s1, self.acc[:, :Hs]], axis=1)
            else:
                self.s1_base += 0
            self.acc = np.concatenate([self.acc[:, Hs:], np.zeros((self.nc, Hs))], axis=1)
            self.frame_in.append(s)
            self.prev_pa = pa; self.prev_ps = ps; self.prev_s = s
            self.a += Hs * (T if idx >= self.pre else 1.0)
            self.k += 1
        keep = int(round(self.a)) - 8
        if keep - self.x_base > 4 * N:
            cut = keep - self.x_base
            self.x = self.x[:, cut:]; self.x_base += cut

    # stage-1 index -> input position (frames).  Output frame idx (0-based incl. pre-roll) is centred at (idx-pre)*Hs + N/2
    def _in_pos(self, j):
        f = (j - self.N / 2) / self.Hs + self.pre
        i0 = int(math.floor(f)); fr = f - i0
        a = i0 - self.frame_base; b = a + 1
        n = len(self.frame_in)
        if n == 0: return 0.0
        a = min(max(a, 0), n - 1); b = min(max(b, 0), n - 1)
        pos = self.frame_in[a] + (self.frame_in[b] - self.frame_in[a]) * fr + self.N / 2
        return max(0.0, pos)

    def _resample(self):
        s1_end = self.s1_base + self.s1.shape[1]
        n_est = int((s1_end - self.rp) / max(self.P, 0.05)) + 8
        if n_est <= 0: return np.zeros((self.nc, 0))
        res = np.zeros((self.nc, n_est)); m = 0
        rp = self.rp; P = self.P; Pt = self.pitch_t; aP = self.aP
        last_cp = self.out_total
        while True:
            i = int(math.floor(rp))
            if i + 2 >= s1_end: break
            t = rp - i; o = i - self.s1_base
            y0 = self.s1[:, o - 1] if o - 1 >= 0 else self.s1[:, o]
            y1 = self.s1[:, o]; y2 = self.s1[:, o + 1]; y3 = self.s1[:, o + 2]
            res[:, m] = y1 + 0.5 * t * (y2 - y0 + t * (2 * y0 - 5 * y1 + 4 * y2 - y3 + t * (3 * (y1 - y2) + y3 - y0)))
            m += 1
            if (self.out_total + m) - last_cp >= 256:
                self.cps.append((self.out_total + m, self._in_pos(rp))); last_cp = self.out_total + m
            rp += P; P += (Pt - P) * aP
            if m >= n_est: break
        self.rp = rp; self.P = P; self.out_total += m
        drop = int(math.floor(self.rp)) - 2 - self.s1_base
        if drop > 4 * self.N:
            self.s1 = self.s1[:, drop:]; self.s1_base += drop
            fKeep = int(math.floor((self.s1_base - self.N / 2) / self.Hs)) + self.pre - 2
            while self.frame_base < fKeep and len(self.frame_in) > 4:
                self.frame_in.pop(0); self.frame_base += 1
        return res[:, :m]

    def process(self, block):
        self.started = True
        self.x = np.concatenate([self.x, block], axis=1)
        self._process_frames()
        out = self._resample()
        if len(self.cps) > 64: self.cps = self.cps[-64:]
        return out

    def finish(self):
        return self.process(np.zeros((self.nc, 3 * self.N)))

    def media_pos_frames(self, out_frame):
        cps = self.cps
        if not cps: return float(out_frame)
        if out_frame <= cps[0][0]:
            f0, p0 = cps[0]; return p0 - (f0 - out_frame) * self.speed_c
        for i in range(1, len(cps)):
            if out_frame <= cps[i][0]:
                f0, p0 = cps[i - 1]; f1, p1 = cps[i]
                return p0 + (p1 - p0) * (out_frame - f0) / max(1, f1 - f0)
        f1, p1 = cps[-1]
        return p1 + (out_frame - f1) * self.speed_c
