package com.player.wave.service

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** A growing queue of audio per channel, addressed by absolute frame numbers. */
private class Fifo(private val channels: Int, initial: Int) {
    var data = Array(channels) { FloatArray(initial) }
    var base = 0L
    var len = 0

    fun end(): Long = base + len

    fun ensure(extra: Int) {
        if (len + extra > data[0].size) {
            val size = max(data[0].size * 2, len + extra)
            for (c in 0 until channels) data[c] = data[c].copyOf(size)
        }
    }

    fun drop(count: Int) {
        if (count <= 0) return
        val n = min(count, len)
        for (c in 0 until channels) System.arraycopy(data[c], n, data[c], 0, len - n)
        base += n
        len -= n
    }

    fun clear() {
        base = 0L
        len = 0
    }
}

/**
 * Changes tempo and pitch of music while it plays, and can be adjusted at any moment without gaps or clicks.
 *
 * Stage 1 changes the speed without changing the pitch with a phase vocoder: the song is cut into long overlapping
 * windows, each window is turned into a spectrum, and the phase of every spectral peak is carried forward so that
 * each note keeps ringing smoothly (the bins around a peak keep their phase relation to it, which keeps the sound
 * tight and un-smeared). Both stereo channels get exactly the same phase correction, so the stereo image stays put.
 * Unlike the old waveform-matching engine nothing is ever skipped or repeated, so there is no wobble at the
 * extremes of the sliders. Stage 2 then reads the result faster or slower to move the pitch.
 * Both targets glide, so a slider that is dragged never makes a jump. It also keeps track of exactly which part of the
 * song is coming out at every moment, so the progress bar stays right.
 */
internal class Stretcher(private val fs: Int, private val nc: Int) {
    private val n: Int          // window length
    private val hs: Int         // output hop (n / 4)
    private val h: Int          // n / 2
    private val win: DoubleArray
    private val norm = 1.0 / 1.5
    private val omega: DoubleArray
    private val aF: Double
    private val aP: Double
    private val pre = 3         // pre-roll frames: they only prime the overlap-add, their output is thrown away

    // FFT tables and work space
    private val cosT: DoubleArray
    private val sinT: DoubleArray
    private val rev: IntArray
    private val fre: DoubleArray
    private val fim: DoubleArray
    private val xr: Array<DoubleArray>
    private val xi: Array<DoubleArray>
    private val mag: DoubleArray
    private val pa: DoubleArray
    private val ps: DoubleArray
    private val prop: DoubleArray
    private val prevPa: DoubleArray
    private val prevPs: DoubleArray
    private val rotR: DoubleArray
    private val rotI: DoubleArray
    private val peaks: IntArray

    var speedT = 1.0
    var pitchT = 1.0

    private val x = Fifo(nc, 32768)
    private var a = 0.0
    private var prevS = 0L
    private var k = 0L
    private val acc: Array<FloatArray>
    private val s1 = Fifo(nc, 32768)
    private val frameIn = ArrayList<Long>()
    private var frameBase = 0L
    private var rp = 0.0
    private var speedC = 1.0
    private var pitchC = 1.0
    private var p = 1.0
    private var started = false
    var outTotal = 0L
        private set

    /** The output of the latest [process] call: [outLen] frames in each channel of [out]. */
    var out = Array(nc) { FloatArray(8192) }
        private set
    var outLen = 0

    private val cpOut = LongArray(256)
    private val cpIn = DoubleArray(256)
    private var cpCount = 0
    private var lastCp = 0L

    init {
        var size = 1024
        while (size < 0.05 * fs) size *= 2
        n = size
        hs = size / 4
        h = size / 2
        win = DoubleArray(n) { 0.5 - 0.5 * cos(2.0 * PI * it / n) }
        omega = DoubleArray(h + 1) { 2.0 * PI * it / n }
        val tau = 0.07
        aF = 1.0 - exp(-(hs.toDouble() / fs) / tau)
        aP = 1.0 - exp(-1.0 / (tau * fs))
        cosT = DoubleArray(n / 2) { cos(2.0 * PI * it / n) }
        sinT = DoubleArray(n / 2) { sin(2.0 * PI * it / n) }
        var bits = 0
        while ((1 shl bits) < n) bits++
        rev = IntArray(n) { i ->
            var r = 0
            var v = i
            for (b in 0 until bits) { r = (r shl 1) or (v and 1); v = v shr 1 }
            r
        }
        fre = DoubleArray(n)
        fim = DoubleArray(n)
        xr = Array(nc) { DoubleArray(h + 1) }
        xi = Array(nc) { DoubleArray(h + 1) }
        mag = DoubleArray(h + 1)
        pa = DoubleArray(h + 1)
        ps = DoubleArray(h + 1)
        prop = DoubleArray(h + 1)
        prevPa = DoubleArray(h + 1)
        prevPs = DoubleArray(h + 1)
        rotR = DoubleArray(h + 1)
        rotI = DoubleArray(h + 1)
        peaks = IntArray(h + 1)
        acc = Array(nc) { FloatArray(n) }
        reset()
    }

    fun reset() {
        x.clear()
        s1.clear()
        for (c in 0 until nc) java.util.Arrays.fill(acc[c], 0f)
        java.util.Arrays.fill(prevPa, 0.0)
        java.util.Arrays.fill(prevPs, 0.0)
        a = -(pre * hs).toDouble()
        prevS = 0L
        k = 0L
        frameIn.clear()
        frameBase = 0L
        rp = 0.0
        speedC = speedT
        pitchC = pitchT
        p = pitchT
        started = false
        outTotal = 0L
        outLen = 0
        cpCount = 0
        lastCp = 0L
    }

    fun setTargets(speed: Double, pitch: Double) {
        speedT = speed
        pitchT = pitch
        if (!started) {
            speedC = speed
            pitchC = pitch
            p = pitch
        }
    }

    /** Feeds [frames] frames of interleaved audio (-1..1). The result is in [out] / [outLen]. */
    fun process(input: FloatArray, frames: Int) {
        started = true
        outLen = 0
        x.ensure(frames)
        for (i in 0 until frames) {
            for (c in 0 until nc) x.data[c][x.len + i] = input[i * nc + c]
        }
        x.len += frames
        processFrames()
        resample()
    }

    /** Pushes silence through so that everything still inside comes out. The result is in [out] / [outLen]. */
    fun finish() {
        val pad = FloatArray(3 * n * nc)
        process(pad, 3 * n)
    }

    /** In-place forward FFT of ([fre], [fim]). */
    private fun fft() {
        for (i in 0 until n) {
            val j = rev[i]
            if (j > i) {
                val tr = fre[i]; fre[i] = fre[j]; fre[j] = tr
                val ti = fim[i]; fim[i] = fim[j]; fim[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val step = n / len
            var i = 0
            while (i < n) {
                var kk = 0
                for (j in i until i + half) {
                    val wr = cosT[kk]
                    val wi = -sinT[kk]
                    val jh = j + half
                    val tr = fre[jh] * wr - fim[jh] * wi
                    val ti = fre[jh] * wi + fim[jh] * wr
                    fre[jh] = fre[j] - tr
                    fim[jh] = fim[j] - ti
                    fre[j] += tr
                    fim[j] += ti
                    kk += step
                }
                i += len
            }
            len = len shl 1
        }
    }

    private fun processFrames() {
        while (true) {
            val inEnd = x.end()
            val s = Math.round(a)
            if (inEnd < s + n) break
            val idx = k
            if (idx > 0) {
                speedC += (speedT - speedC) * aF
                pitchC += (pitchT - pitchC) * aF
            }
            val t = speedC / max(p, 1e-3)

            // analysis: window and transform every channel
            for (c in 0 until nc) {
                val src = x.data[c]
                for (i in 0 until n) {
                    val pos = s + i - x.base
                    fre[i] = if (pos >= 0 && pos < x.len) src[pos.toInt()] * win[i] else 0.0
                    fim[i] = 0.0
                }
                fft()
                val rr = xr[c]
                val ri = xi[c]
                for (b in 0..h) { rr[b] = fre[b]; ri[b] = fim[b] }
            }
            // phases are worked out on the mid signal, so both channels get the same correction
            for (b in 0..h) {
                var mr = 0.0
                var mi = 0.0
                for (c in 0 until nc) { mr += xr[c][b]; mi += xi[c][b] }
                mr /= nc
                mi /= nc
                mag[b] = sqrt(mr * mr + mi * mi)
                pa[b] = atan2(mi, mr)
            }

            if (idx <= pre) {
                for (b in 0..h) ps[b] = pa[b]
            } else {
                val da = max(1L, s - prevS)
                val dad = da.toDouble()
                val track = da <= 0.8 * n
                for (b in 0..h) {
                    var inst = omega[b]
                    if (track) {
                        var dph = pa[b] - prevPa[b] - omega[b] * dad
                        dph -= 2.0 * PI * Math.rint(dph / (2.0 * PI))
                        inst += dph / dad
                    }
                    prop[b] = prevPs[b] + inst * hs
                }
                // identity phase locking: every bin follows the peak it belongs to
                var pc = 0
                for (b in 2..h - 2) {
                    val m = mag[b]
                    if (m > mag[b - 1] && m > mag[b + 1] && m >= mag[b - 2] && m >= mag[b + 2]) {
                        peaks[pc++] = b
                    }
                }
                if (pc == 0) {
                    for (b in 0..h) ps[b] = prop[b]
                } else {
                    var pi = 0
                    for (b in 0..h) {
                        while (pi < pc - 1 && b >= (peaks[pi] + peaks[pi + 1]) / 2 + 1) pi++
                        val pk = peaks[pi]
                        ps[b] = prop[pk] + (pa[b] - pa[pk])
                    }
                }
            }
            for (b in 0..h) {
                val d = ps[b] - pa[b]
                rotR[b] = cos(d)
                rotI[b] = sin(d)
            }
            rotR[0] = 1.0; rotI[0] = 0.0
            rotR[h] = 1.0; rotI[h] = 0.0

            // synthesis: rotate, transform back, window, add
            for (c in 0 until nc) {
                val rr = xr[c]
                val ri = xi[c]
                // inverse FFT through the forward one: feed the conjugate, keep the real part
                for (b in 0..h) {
                    val yr = rr[b] * rotR[b] - ri[b] * rotI[b]
                    val yi = rr[b] * rotI[b] + ri[b] * rotR[b]
                    fre[b] = yr
                    fim[b] = -yi
                    if (b in 1 until h) {
                        fre[n - b] = yr
                        fim[n - b] = yi
                    }
                }
                fft()
                val ac = acc[c]
                val scale = norm / n
                for (i in 0 until n) ac[i] += (fre[i] * scale * win[i]).toFloat()
                if (idx >= pre) {
                    s1.ensure(hs)
                    System.arraycopy(ac, 0, s1.data[c], s1.len, hs)
                }
                System.arraycopy(ac, hs, ac, 0, n - hs)
                java.util.Arrays.fill(ac, n - hs, n, 0f)
            }
            if (idx >= pre) s1.len += hs

            for (b in 0..h) { prevPa[b] = pa[b]; prevPs[b] = ps[b] }
            frameIn.add(s)
            prevS = s
            a += if (idx >= pre) hs * t else hs.toDouble()
            k++
        }
        // let go of input that nobody needs any more
        val keepFrom = Math.round(a) - 8
        if (keepFrom - x.base > 4L * n) x.drop((keepFrom - x.base).toInt())
    }

    /** The position in the original song (in frames) of the stage-1 sample [s1Index]. */
    private fun inPos(s1Index: Double): Double {
        val f = (s1Index - n / 2.0) / hs + pre
        val i0 = floor(f).toLong()
        val fr = f - i0
        val size = frameIn.size
        if (size == 0) return 0.0
        val ia = min(max((i0 - frameBase).toInt(), 0), size - 1)
        val ib = min(max((i0 - frameBase).toInt() + 1, 0), size - 1)
        val fa = frameIn[ia].toDouble()
        val fb = frameIn[ib].toDouble()
        return max(0.0, fa + (fb - fa) * fr + n / 2.0)
    }

    private fun addCheckpoint(outFrame: Long, position: Double) {
        if (cpCount == cpOut.size) {
            System.arraycopy(cpOut, cpOut.size / 2, cpOut, 0, cpOut.size / 2)
            System.arraycopy(cpIn, cpIn.size / 2, cpIn, 0, cpIn.size / 2)
            cpCount = cpOut.size / 2
        }
        cpOut[cpCount] = outFrame
        cpIn[cpCount] = position
        cpCount++
    }

    private fun ensureOut(extra: Int) {
        if (outLen + extra > out[0].size) {
            val size = max(out[0].size * 2, outLen + extra)
            out = Array(nc) { out[it].copyOf(size) }
        }
    }

    /** Stage 2: reads stage 1 at the (gliding) pitch ratio with cubic interpolation. */
    private fun resample() {
        val s1End = s1.end()
        var rpl = rp
        var pc = p
        val pt = pitchT
        val ap = aP
        val need = (((s1End - rpl) / max(pc, 0.05)).toInt() + 16)
        if (need > 0) ensureOut(need)
        while (true) {
            val i = floor(rpl).toLong()
            if (i + 2 >= s1End) break
            val o = (i - s1.base).toInt()
            if (o < 0) { rpl = s1.base.toDouble() + 1.0; continue }
            if (outLen >= out[0].size) ensureOut(4096)
            val tt = (rpl - i).toFloat()
            for (c in 0 until nc) {
                val dd = s1.data[c]
                val y1 = dd[o]
                val y0 = if (o >= 1) dd[o - 1] else y1
                val y2 = dd[o + 1]
                val y3 = dd[o + 2]
                out[c][outLen] = y1 + 0.5f * tt * (y2 - y0 + tt * (2f * y0 - 5f * y1 + 4f * y2 - y3 + tt * (3f * (y1 - y2) + y3 - y0)))
            }
            outLen++
            outTotal++
            if (outTotal - lastCp >= 256) {
                addCheckpoint(outTotal, inPos(rpl))
                lastCp = outTotal
            }
            rpl += pc
            pc += (pt - pc) * ap
        }
        rp = rpl
        p = pc
        // let go of stage-1 audio behind the read position
        val drop = (floor(rp).toLong() - 2 - s1.base).toInt()
        if (drop > 4 * n) {
            s1.drop(drop)
            val fKeep = floor((s1.base - n / 2.0) / hs).toLong() + pre - 2
            while (frameBase < fKeep && frameIn.size > 4) {
                frameIn.removeAt(0)
                frameBase++
            }
        }
    }

    /** The position in the original song (in frames) of a frame of output counted since the stream began. */
    fun mediaPosFrames(outFrame: Long): Double {
        if (cpCount == 0) return outFrame.toDouble()
        if (outFrame <= cpOut[0]) return cpIn[0] - (cpOut[0] - outFrame) * speedC
        for (i in 1 until cpCount) {
            if (outFrame <= cpOut[i]) {
                val f0 = cpOut[i - 1]
                val f1 = cpOut[i]
                return cpIn[i - 1] + (cpIn[i] - cpIn[i - 1]) * (outFrame - f0) / max(1L, f1 - f0)
            }
        }
        return cpIn[cpCount - 1] + (outFrame - cpOut[cpCount - 1]) * speedC
    }
}
