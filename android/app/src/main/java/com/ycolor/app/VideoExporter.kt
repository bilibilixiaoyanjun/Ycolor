package com.ycolor.app

import android.content.Context
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 时间轴视频导出：H.264 逐帧编码 + 源音频直通。
 *
 * 每一帧都由 [Editor.renderTimelineFrame] 生成（与预览共用同一条 Rust 管线），
 * 因此导出结果与预览一致。音频直接拷贝源文件里的压缩样本，
 * 只有编码格式完全相同的片段才会写入，不一致时整条音轨静音并给出提示。
 */
class VideoExporter(
    private val context: Context,
    private val editor: Editor,
    private val state: GradeState,
    private val project: VideoProject,
) {
    /** 导出结束后给用户的附加说明（例如「音频格式不一致，已静音」）。 */
    var note: String? = null
        private set

    private val bufferInfo = MediaCodec.BufferInfo()

    fun export(onProgress: (Float) -> Unit): File {
        val json = state.paramsJson()
        val clips = project.clips.toList()
        require(clips.isNotEmpty()) { "时间轴是空的" }

        val (canvasW, canvasH) = editor.canvasSize(json)
        val shrink = min(1.0, EXPORT_MAX_EDGE.toDouble() / max(canvasW, canvasH))
        val w = ((canvasW * shrink).roundToInt() and 1.inv()).coerceAtLeast(16)
        val h = ((canvasH * shrink).roundToInt() and 1.inv()).coerceAtLeast(16)
        val fps = clips.first().fps.coerceIn(1.0, 60.0)

        val audioFormat = sharedAudioFormat(clips)
        if (audioFormat == null && clips.any { it.hasAudio }) {
            note = "音频格式不一致，已静音"
        }

        val out = File(context.cacheDir, "ycolor-export-${System.currentTimeMillis()}.mp4")
        val muxer = MediaMuxer(out.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var audioTrack = -1
        var videoTrack = -1
        var started = false
        var encoder: MediaCodec? = null

        fun drainVideo(waitUs: Int): Boolean {
            val codec = encoder ?: return true
            while (true) {
                val index = codec.dequeueOutputBuffer(bufferInfo, waitUs.toLong())
                if (index == MediaCodec.INFO_TRY_AGAIN_LATER) return false
                if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    if (videoTrack < 0) {
                        videoTrack = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        started = true
                    }
                    continue
                }
                if (index < 0) continue
                val buffer = codec.getOutputBuffer(index)
                if (buffer != null) {
                    if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        bufferInfo.size = 0
                    }
                    if (bufferInfo.size > 0 && videoTrack >= 0) {
                        buffer.position(bufferInfo.offset)
                        buffer.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(videoTrack, buffer, bufferInfo)
                    }
                }
                codec.releaseOutputBuffer(index, false)
                if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return true
            }
        }

        try {
            if (audioFormat != null) audioTrack = muxer.addTrack(audioFormat)

            val codec = createEncoder(w, h, fps)
            encoder = codec

            fun queue(rgba: ByteArray, ptsUs: Long) {
                var guard = 0
                while (guard++ < 400) {
                    drainVideo(0)
                    val index = codec.dequeueInputBuffer(10_000)
                    if (index >= 0) {
                        val image = codec.getInputImage(index)
                            ?: error("设备编码器不支持 YUV420 图像输入")
                        fillYuv(image, rgba, w, h)
                        codec.queueInputBuffer(index, 0, w * h * 3 / 2, ptsUs, 0)
                        return
                    }
                }
                error("编码器长时间没有空闲输入缓冲")
            }

            val totalFrames = clips.sumOf { max(1, (it.durationSec * fps).roundToInt()) }
            var frameIndex = 0L
            var clipStart = 0.0

            for (clip in clips) {
                val decoder = editor.decoderFor(clip)
                val frames = max(1, (clip.durationSec * fps).roundToInt())
                for (i in 0 until frames) {
                    if (decoder != null) {
                        val local = i / fps
                        val src = decoder.frameAt(clip.inUs + (local * 1_000_000.0).toLong())
                        if (src != null) {
                            val rgba = editor.renderTimelineFrame(
                                src,
                                json,
                                clipStart + local,
                                w,
                                h,
                            )
                            src.recycle()
                            queue(rgba, (frameIndex * 1_000_000.0 / fps).toLong())
                        }
                    }
                    frameIndex++
                    if (frameIndex % 3L == 0L) {
                        onProgress((frameIndex.toFloat() / totalFrames).coerceIn(0f, 1f))
                    }
                }
                if (audioTrack >= 0) copyAudio(muxer, audioTrack, clip, clipStart, audioFormat)
                clipStart += clip.durationSec
                onProgress((frameIndex.toFloat() / totalFrames).coerceIn(0f, 1f))
            }

            // 收尾：送 EOS 并把剩余帧全部取出来。
            val endPts = (frameIndex * 1_000_000.0 / fps).toLong()
            var guard = 0
            while (guard++ < 400) {
                drainVideo(0)
                val index = codec.dequeueInputBuffer(10_000)
                if (index >= 0) {
                    codec.queueInputBuffer(index, 0, 0, endPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    break
                }
            }
            val deadline = SystemClock.uptimeMillis() + 8_000
            while (SystemClock.uptimeMillis() < deadline && !drainVideo(10)) {
                // 等待编码器把队列里的帧吐完
            }
            if (videoTrack < 0) error("编码器没有输出视频帧")
            onProgress(1f)
        } finally {
            try {
                encoder?.stop()
            } catch (t: Throwable) {
            }
            encoder?.release()
            if (started) {
                try {
                    muxer.stop()
                } catch (t: Throwable) {
                }
            }
            muxer.release()
        }
        return out
    }

    /** 所有带音轨的片段必须共用同一份编码格式，否则整条音轨静音。 */
    private fun sharedAudioFormat(clips: List<Clip>): MediaFormat? {
        var shared: MediaFormat? = null
        for (clip in clips) {
            if (!clip.hasAudio) continue
            val format = probeAudio(clip) ?: return null
            if (shared == null) {
                shared = format
            } else if (!sameAudio(shared, format)) {
                return null
            }
        }
        return shared
    }

    private fun probeAudio(clip: Clip): MediaFormat? {
        val extractor = MediaExtractor()
        return try {
            extractor.setDataSource(context, clip.uri, null)
            for (i in 0 until extractor.trackCount) {
                val format = extractor.getTrackFormat(i)
                if (format.getString(MediaFormat.KEY_MIME).orEmpty().startsWith("audio/")) {
                    return format
                }
            }
            null
        } catch (t: Throwable) {
            null
        } finally {
            extractor.release()
        }
    }

    private fun sameAudio(a: MediaFormat, b: MediaFormat): Boolean =
        a.getString(MediaFormat.KEY_MIME) == b.getString(MediaFormat.KEY_MIME) &&
            a.getInteger(MediaFormat.KEY_SAMPLE_RATE) == b.getInteger(MediaFormat.KEY_SAMPLE_RATE) &&
            a.getInteger(MediaFormat.KEY_CHANNEL_COUNT) ==
            b.getInteger(MediaFormat.KEY_CHANNEL_COUNT) &&
            csd(a)?.contentEquals(csd(b) ?: ByteArray(0)) == true

    private fun csd(format: MediaFormat): ByteArray? =
        format.getByteBuffer("csd-0")?.let { buffer ->
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            buffer.rewind()
            bytes
        }

    /** 把片段区间内的压缩音频样本直接写进 muxer，时间轴位置按 [offsetSec] 平移。 */
    private fun copyAudio(
        muxer: MediaMuxer,
        track: Int,
        clip: Clip,
        offsetSec: Double,
        format: MediaFormat?,
    ) {
        if (format == null || !clip.hasAudio) return
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, clip.uri, null)
            var index = -1
            for (i in 0 until extractor.trackCount) {
                val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME).orEmpty()
                if (mime.startsWith("audio/")) {
                    index = i
                    break
                }
            }
            if (index < 0) return
            extractor.selectTrack(index)
            extractor.seekTo(clip.inUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            val buffer = ByteBuffer.allocate(256 * 1024)
            val info = MediaCodec.BufferInfo()
            val offsetUs = (offsetSec * 1_000_000.0).toLong()
            while (true) {
                val size = extractor.readSampleData(buffer, 0)
                if (size < 0) break
                val time = extractor.sampleTime
                if (time > clip.outUs) break
                if (time >= clip.inUs) {
                    info.set(0, size, offsetUs + (time - clip.inUs), 0)
                    buffer.position(0)
                    buffer.limit(size)
                    muxer.writeSampleData(track, buffer, info)
                }
                if (!extractor.advance()) break
            }
        } catch (t: Throwable) {
            note = "部分音频无法写入，已跳过"
        } finally {
            extractor.release()
        }
    }

    private fun createEncoder(w: Int, h: Int, fps: Double): MediaCodec {
        val bitrate = (w.toLong() * h * fps * 0.12).toInt().coerceIn(3_000_000, 60_000_000)
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, w, h).apply {
            setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
            )
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps.roundToInt())
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        codec.start()
        return codec
    }

    /**
     * RGBA8 → YUV420（BT.709 limited range），按平面自己的 rowStride / pixelStride 写入，
     * 因此对 planar 与 semi-planar 布局都适用。
     */
    private fun fillYuv(image: Image, rgba: ByteArray, w: Int, h: Int) {
        val planes = image.planes
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer

        for (y in 0 until h) {
            val rowOffset = y * yPlane.rowStride
            var o = y * w * 4
            for (x in 0 until w) {
                val r = rgba[o].toInt() and 0xFF
                val g = rgba[o + 1].toInt() and 0xFF
                val b = rgba[o + 2].toInt() and 0xFF
                val luma = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yBuffer.put(
                    rowOffset + x * yPlane.pixelStride,
                    luma.coerceIn(16, 235).toByte(),
                )
                o += 4
            }
        }

        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val cw = (w + 1) / 2
        val ch = (h + 1) / 2
        for (cy in 0 until ch) {
            for (cx in 0 until cw) {
                var r = 0
                var g = 0
                var b = 0
                for (dy in 0..1) {
                    val sy = min(cy * 2 + dy, h - 1)
                    for (dx in 0..1) {
                        val sx = min(cx * 2 + dx, w - 1)
                        val o = (sy * w + sx) * 4
                        r += rgba[o].toInt() and 0xFF
                        g += rgba[o + 1].toInt() and 0xFF
                        b += rgba[o + 2].toInt() and 0xFF
                    }
                }
                r /= 4
                g /= 4
                b /= 4
                val u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                val v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                uBuffer.put(
                    cy * uPlane.rowStride + cx * uPlane.pixelStride,
                    u.coerceIn(16, 240).toByte(),
                )
                vBuffer.put(
                    cy * vPlane.rowStride + cx * vPlane.pixelStride,
                    v.coerceIn(16, 240).toByte(),
                )
            }
        }
    }

    private companion object {
        /** 手机编码器与内存的折中上限；超出时等比缩小。 */
        const val EXPORT_MAX_EDGE = 1920
    }
}
