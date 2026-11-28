package com.chroma.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PixelFormat
import android.media.Image
import android.media.ImageReader
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.SystemClock
import android.view.Surface
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.Closeable
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** 时间轴上的一个视频片段。[inUs]–[outUs] 是保留的源区间。 */
data class Clip(
    val id: Int,
    val uri: Uri,
    val name: String,
    val durationUs: Long,
    val inUs: Long,
    val outUs: Long,
    val width: Int,
    val height: Int,
    val fps: Double,
    val rotation: Int,
    val hasAudio: Boolean,
) {
    val durationSec: Double get() = (outUs - inUs) / 1_000_000.0
}

/** 播放头落在哪个片段的哪个时刻。 */
data class Playhead(val index: Int, val clip: Clip, val localSec: Double, val startSec: Double)

/** 视频时间轴 V1：单轨顺序拼接，与桌面端一致。 */
class VideoProject {
    val clips = mutableStateListOf<Clip>()
    var selected by mutableIntStateOf(-1)
    var playhead by mutableStateOf(0.0)
    var playing by mutableStateOf(false)
    val thumbs = mutableStateMapOf<Int, Bitmap>()

    /** 时间轴结构版本号：片段增删、剪开、入出点变化后自增，驱动预览重算。 */
    var revision by mutableIntStateOf(0)

    /** 工程尺寸，取自第一个片段（桌面端同样规则）。 */
    var width by mutableStateOf(0)
        private set
    var height by mutableStateOf(0)
        private set

    val total: Double get() = clips.sumOf { it.durationSec }
    val isActive: Boolean get() = clips.isNotEmpty()

    fun setSize(w: Int, h: Int) {
        width = w
        height = h
    }

    fun clipAt(time: Double): Playhead? {
        if (clips.isEmpty()) return null
        var start = 0.0
        for ((i, clip) in clips.withIndex()) {
            val end = start + clip.durationSec
            if (time < end || i == clips.lastIndex) {
                val local = (time - start).coerceIn(0.0, clip.durationSec)
                return Playhead(i, clip, local, start)
            }
            start = end
        }
        return null
    }

    fun clear() {
        clips.clear()
        thumbs.values.forEach { it.recycle() }
        thumbs.clear()
        playhead = 0.0
        playing = false
        selected = -1
        width = 0
        height = 0
    }

    /** 在播放头处剪开当前片段。 */
    fun split() {
        val ph = clipAt(playhead) ?: return
        val cutUs = ph.clip.inUs + (ph.localSec * 1_000_000.0).toLong()
        if (cutUs <= ph.clip.inUs + 50_000L || cutUs >= ph.clip.outUs - 50_000L) return
        val base = (clips.maxOfOrNull { it.id } ?: 0) + 1
        val left = ph.clip.copy(id = base, outUs = cutUs)
        val right = ph.clip.copy(id = base + 1, inUs = cutUs)
        clips[ph.index] = left
        clips.add(ph.index + 1, right)
        selected = ph.index + 1
        playhead = ph.startSec + left.durationSec
    }

    fun removeSelected() {
        if (selected !in clips.indices) return
        val clip = clips.removeAt(selected)
        thumbs.remove(clip.id)?.recycle()
        selected = clips.lastIndex
        playhead = playhead.coerceIn(0.0, total)
    }
}

/** 只用 MediaExtractor 读元信息，不启动解码器。 */
object MediaProbe {
    data class Info(
        val durationUs: Long,
        val width: Int,
        val height: Int,
        val fps: Double,
        val rotation: Int,
        val hasAudio: Boolean,
    )

    fun probe(context: Context, uri: Uri): Info? {
        val extractor = MediaExtractor()
        return try {
            extractor.setDataSource(context, uri, null)
            var videoTrack = -1
            var hasAudio = false
            var duration = 0L
            var width = 0
            var height = 0
            var fps = 30.0
            var rotation = 0
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    hasAudio = true
                } else if (mime.startsWith("video/") && videoTrack < 0) {
                    videoTrack = i
                    width = f.getInteger(MediaFormat.KEY_WIDTH)
                    height = f.getInteger(MediaFormat.KEY_HEIGHT)
                    duration = if (f.containsKey(MediaFormat.KEY_DURATION)) {
                        f.getLong(MediaFormat.KEY_DURATION)
                    } else {
                        0L
                    }
                    if (f.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                        fps = f.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble()
                    }
                    if (f.containsKey(MediaFormat.KEY_ROTATION)) {
                        rotation = f.getInteger(MediaFormat.KEY_ROTATION)
                    }
                }
            }
            if (videoTrack < 0 || width <= 0 || height <= 0 || duration <= 0) return null
            val swap = rotation % 180 != 0
            Info(
                durationUs = duration,
                width = if (swap) height else width,
                height = if (swap) width else height,
                fps = fps.coerceIn(1.0, 240.0),
                rotation = rotation,
                hasAudio = hasAudio,
            )
        } catch (t: Throwable) {
            null
        } finally {
            extractor.release()
        }
    }
}

/**
 * 单片段解码器：MediaExtractor + MediaCodec，输出到 [ImageReader]（RGBA_8888），
 * 每次取播放头附近的一帧。与桌面端「逐帧解码」等价。
 */
class ClipDecoder(context: Context, private val uri: Uri) : Closeable {
    private val extractor = MediaExtractor()
    private val bufferInfo = MediaCodec.BufferInfo()
    private var decoder: MediaCodec? = null
    private var reader: ImageReader? = null
    private var surface: Surface? = null

    val width: Int
    val height: Int
    val rotation: Int
    val hasAudio: Boolean

    private var pendingSeek = true
    private var eos = false
    private var lastTargetUs = -1L

    init {
        extractor.setDataSource(context, uri, null)
        var videoTrack = -1
        var audio = false
        for (i in 0 until extractor.trackCount) {
            val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME).orEmpty()
            if (mime.startsWith("video/") && videoTrack < 0) videoTrack = i
            if (mime.startsWith("audio/")) audio = true
        }
        require(videoTrack >= 0) { "没有视频流" }
        hasAudio = audio
        extractor.selectTrack(videoTrack)
        val format = extractor.getTrackFormat(videoTrack)

        val w = format.getInteger(MediaFormat.KEY_WIDTH)
        val h = format.getInteger(MediaFormat.KEY_HEIGHT)
        rotation = if (format.containsKey(MediaFormat.KEY_ROTATION)) {
            format.getInteger(MediaFormat.KEY_ROTATION)
        } else {
            0
        }
        val swap = rotation % 180 != 0
        width = if (swap) h else w
        height = if (swap) w else h

        val mime = format.getString(MediaFormat.KEY_MIME)!!
        val dec = MediaCodec.createDecoderByType(mime)
        val r = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 2)
        dec.configure(format, r.surface, null, 0)
        dec.start()
        decoder = dec
        reader = r
        surface = r.surface
    }

    /** 取目标时刻（近似）的一帧；没有画面时返回 null。 */
    fun frameAt(timeUs: Long): Bitmap? {
        val dec = decoder ?: return null
        if (pendingSeek || timeUs < lastTargetUs - 120_000L || timeUs > lastTargetUs + 700_000L) {
            seek(timeUs)
        }
        lastTargetUs = timeUs

        var guard = 0
        while (guard++ < 1200) {
            if (!eos) {
                val inIdx = dec.dequeueInputBuffer(5_000)
                if (inIdx >= 0) {
                    val buf = dec.getInputBuffer(inIdx)
                    val size = if (buf == null) -1 else extractor.readSampleData(buf, 0)
                    if (size < 0) {
                        dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        eos = true
                    } else {
                        dec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
                        extractor.advance()
                    }
                }
            }

            val outIdx = dec.dequeueOutputBuffer(bufferInfo, 5_000)
            if (outIdx >= 0) {
                if (bufferInfo.size > 0) {
                    drainReader()
                    dec.releaseOutputBuffer(outIdx, true)
                    val bmp = awaitImage()
                    if (bmp != null) {
                        if (bufferInfo.presentationTimeUs >= timeUs) return bmp
                        bmp.recycle()
                    }
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
                } else {
                    dec.releaseOutputBuffer(outIdx, false)
                }
            } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                // 尺寸以配置为准，无需额外处理
            } else if (eos) {
                break
            }
        }
        return null
    }

    private fun seek(timeUs: Long) {
        extractor.seekTo(timeUs.coerceAtLeast(0), MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        decoder?.flush()
        drainReader()
        pendingSeek = false
        eos = false
    }

    private fun drainReader() {
        val r = reader ?: return
        while (true) {
            val img = try {
                r.acquireLatestImage()
            } catch (t: Throwable) {
                null
            } ?: return
            img.close()
        }
    }

    private fun awaitImage(): Bitmap? {
        val r = reader ?: return null
        val deadline = SystemClock.uptimeMillis() + 400
        while (SystemClock.uptimeMillis() < deadline) {
            val img = try {
                r.acquireLatestImage()
            } catch (t: Throwable) {
                null
            }
            if (img == null) {
                Thread.sleep(2)
                continue
            }
            try {
                return imageToBitmap(img)
            } finally {
                img.close()
            }
        }
        return null
    }

    /** ImageReader 的 RGBA 行可能带 padding，逐行搬到紧凑 Bitmap。 */
    private fun imageToBitmap(img: Image): Bitmap {
        val w = img.width
        val h = img.height
        val plane = img.planes[0]
        val buf = plane.buffer
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val bytesPerRow = w * pixelStride
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        if (rowStride == bytesPerRow) {
            buf.rewind()
            bmp.copyPixelsFromBuffer(buf)
        } else {
            val tight = ByteArray(bytesPerRow * h)
            val row = ByteArray(rowStride)
            for (y in 0 until h) {
                buf.position(y * rowStride)
                val n = min(rowStride, buf.remaining())
                buf.get(row, 0, n)
                System.arraycopy(row, 0, tight, y * bytesPerRow, bytesPerRow)
            }
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(tight))
        }
        return applyRotation(bmp)
    }

    private fun applyRotation(src: Bitmap): Bitmap {
        val deg = rotation % 360
        if (deg == 0) return src
        val matrix = Matrix().apply { postRotate(deg.toFloat()) }
        val out = Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
        if (out !== src) src.recycle()
        return out
    }

    override fun close() {
        try {
            decoder?.stop()
        } catch (t: Throwable) {
        }
        decoder?.release()
        decoder = null
        reader?.close()
        reader = null
        surface?.release()
        surface = null
        extractor.release()
    }
}

/** 把预览画布压到长边 [longest]，并保证宽高为偶数（编码器要求）。 */
fun evenSize(w: Int, h: Int, longest: Int): Pair<Int, Int> {
    val scale = min(1.0, longest.toDouble() / max(w, h).coerceAtLeast(1))
    val ow = ((w * scale).roundToInt() and 1.inv()).coerceAtLeast(2)
    val oh = ((h * scale).roundToInt() and 1.inv()).coerceAtLeast(2)
    return ow to oh
}
