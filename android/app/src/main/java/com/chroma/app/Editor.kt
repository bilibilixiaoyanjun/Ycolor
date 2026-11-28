package com.chroma.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** RGBA8 与 Bitmap 之间转换。用 getPixels/setPixels，避免字节序差异。 */
object Pixels {
    fun toRgba(bmp: Bitmap): ByteArray {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val out = ByteArray(w * h * 4)
        for (i in px.indices) {
            val c = px[i]
            val o = i * 4
            out[o] = (c shr 16 and 0xFF).toByte()
            out[o + 1] = (c shr 8 and 0xFF).toByte()
            out[o + 2] = (c and 0xFF).toByte()
            out[o + 3] = (c ushr 24).toByte()
        }
        return out
    }

    fun fromRgba(bytes: ByteArray, w: Int, h: Int): Bitmap {
        val px = IntArray(w * h)
        for (i in px.indices) {
            val o = i * 4
            px[i] = ((bytes[o + 3].toInt() and 0xFF) shl 24) or
                ((bytes[o].toInt() and 0xFF) shl 16) or
                ((bytes[o + 1].toInt() and 0xFF) shl 8) or
                (bytes[o + 2].toInt() and 0xFF)
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }
}

/**
 * 调色会话：图片或视频工程 + 参数 + 导出。
 *
 * 渲染全部走 Rust 内核（[Native.render]），预览与导出使用同一套参数，
 * 所以手机上看到的画面就是导出的画面；裁切、蒙版、LUT、预设与桌面端共用结构。
 */
class Editor(private val context: Context, private val state: GradeState) {
    /** 图片：原图（导出用）。 */
    var imageSource by mutableStateOf<Bitmap?>(null)
        private set

    /** 图片：预览用的小图，拖动滑块时只算这一张。 */
    var previewSource by mutableStateOf<Bitmap?>(null)
        private set

    /** 调色后的预览图。 */
    var preview by mutableStateOf<Bitmap?>(null)
        private set

    var rendering by mutableStateOf(false)
        private set

    var exporting by mutableStateOf(false)
        private set

    var exportProgress by mutableStateOf(0f)
        private set

    /** 一次性提示（导入完成、导出成功等），弹完即清空。 */
    var message by mutableStateOf<String?>(null)

    val video = VideoProject()

    private val worker = Dispatchers.Default.limitedParallelism(1)
    private val decoders = HashMap<Int, ClipDecoder>()

    // ---------------- 图片 ----------------

    /** 从相册选中的图片载入编辑器；同时清空视频时间轴。 */
    suspend fun openImage(uri: Uri) = withContext(Dispatchers.IO) {
        val bmp = decode(uri) ?: run {
            message = "这张图片读不出来，换一张试试"
            return@withContext
        }
        val src = scaleTo(bmp, PREVIEW_MAX_IMAGE)
        withContext(Dispatchers.Main) {
            closeDecoders()
            video.clear()
            imageSource = bmp
            previewSource = src
            preview = src
            state.reset()
            message = "已载入 ${bmp.width} × ${bmp.height}"
        }
    }

    // ---------------- 视频 ----------------

    /** 追加视频片段到时间轴末尾。 */
    suspend fun addVideos(uris: List<Uri>) = withContext(Dispatchers.IO) {
        if (!Native.loaded) {
            message = "调色内核未加载，无法处理视频"
            return@withContext
        }
        val added = ArrayList<Clip>()
        for (uri in uris) {
            val info = MediaProbe.probe(context, uri) ?: continue
            val id = ((video.clips.maxOfOrNull { it.id } ?: 0) + 1) + added.size
            added += Clip(
                id = id,
                uri = uri,
                name = displayName(uri),
                durationUs = info.durationUs,
                inUs = 0L,
                outUs = info.durationUs,
                width = info.width,
                height = info.height,
                fps = info.fps,
                rotation = info.rotation,
                hasAudio = info.hasAudio,
            )
        }
        if (added.isEmpty()) {
            message = "没有可用的视频片段"
            return@withContext
        }
        withContext(Dispatchers.Main) {
            imageSource = null
            previewSource = null
            if (!video.isActive) video.setSize(added.first().width, added.first().height)
            video.clips.addAll(added)
            video.selected = video.clips.lastIndex
            video.revision++
            message = "已添加 ${added.size} 个片段，共 ${"%.1f".format(video.total)} 秒"
        }
        for (clip in added) makeThumb(clip)
        renderPreview()
    }

    private suspend fun makeThumb(clip: Clip) {
        val raw = withContext(Dispatchers.IO) {
            runCatching {
                ClipDecoder(context, clip.uri).use { it.frameAt((clip.inUs + clip.outUs) / 2) }
            }.getOrNull()
        } ?: return
        val thumb = scaleTo(raw, 160)
        if (thumb !== raw) raw.recycle()
        withContext(Dispatchers.Main) { video.thumbs[clip.id] = thumb }
    }

    /** 调整片段保留区间（秒）。 */
    fun trimClip(index: Int, inSec: Double, outSec: Double) {
        if (index !in video.clips.indices) return
        val clip = video.clips[index]
        val inUs = (inSec * 1_000_000.0).toLong().coerceIn(0L, clip.durationUs - 100_000L)
        val outUs = (outSec * 1_000_000.0).toLong().coerceIn(inUs + 100_000L, clip.durationUs)
        video.clips[index] = clip.copy(inUs = inUs, outUs = outUs)
        video.revision++
        video.playhead = video.playhead.coerceIn(0.0, video.total)
    }

    fun splitClip() {
        video.split()
        video.revision++
    }

    fun removeSelectedClip() {
        val id = video.clips.getOrNull(video.selected)?.id
        video.removeSelected()
        if (id != null) decoders.remove(id)?.close()
        video.revision++
    }

    fun seekTo(seconds: Double) {
        video.playhead = seconds.coerceIn(0.0, video.total)
    }

    // ---------------- 渲染 ----------------

    /** 按当前参数重算预览（协程被取消时会自动丢弃过期结果）。 */
    suspend fun renderPreview() {
        if (!Native.loaded) {
            message = "调色内核未加载，无法预览"
            return
        }
        val json = state.paramsJson()
        rendering = true
        try {
            val out = withContext(worker) {
                if (video.isActive) renderVideoFrame(json) else renderImageFrame(json)
            }
            if (out != null) preview = out
        } catch (c: CancellationException) {
            throw c
        } catch (t: Throwable) {
            message = "渲染失败：${t.message}"
        } finally {
            rendering = false
        }
    }

    private fun renderImageFrame(json: String): Bitmap? {
        val src = previewSource ?: return null
        val cropped = cropPad(src, json)
        val graded = grade(cropped, json, -1.0)
        if (cropped !== src) cropped.recycle()
        return graded
    }

    private fun renderVideoFrame(json: String): Bitmap? {
        val ph = video.clipAt(video.playhead) ?: return preview
        val src = decoderFor(ph.clip)?.frameAt(
            (ph.clip.inUs + ph.localSec * 1_000_000.0).toLong(),
        ) ?: return preview
        val info = Native.geometryInfo(video.width, video.height, src.width, src.height, json)
        val (ow, oh) = evenSize(info[4], info[5], PREVIEW_MAX_VIDEO)
        val composed = composeFrame(src, info, ow, oh)
        src.recycle()
        val graded = grade(composed, json, ph.startSec + ph.localSec)
        composed.recycle()
        return graded
    }

    /** 按几何把源帧裁切并等比放进画布（黑边）。 */
    private fun composeFrame(src: Bitmap, info: IntArray, outW: Int, outH: Int): Bitmap {
        val x = info[0]
        val y = info[1]
        val cw = info[2]
        val ch = info[3]
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.BLACK)
        val fit = min(outW.toDouble() / cw, outH.toDouble() / ch)
        val dw = (cw * fit).roundToInt()
        val dh = (ch * fit).roundToInt()
        val dx = (outW - dw) / 2
        val dy = (outH - dh) / 2
        canvas.drawBitmap(
            src,
            Rect(x, y, x + cw, y + ch),
            Rect(dx, dy, dx + dw, dy + dh),
            Paint(Paint.FILTER_BITMAP_FLAG),
        )
        return out
    }

    /** 图片几何：裁切 + 补黑边；无裁切时直接返回原图。 */
    private fun cropPad(src: Bitmap, json: String): Bitmap {
        if (state.geometry.isIdentity) return src
        val info = Native.geometryInfo(src.width, src.height, src.width, src.height, json)
        val rgba = Pixels.toRgba(src)
        val out = Native.cropPad(rgba, src.width, src.height, json)
        return Pixels.fromRgba(out, info[4], info[5])
    }

    private fun grade(bmp: Bitmap, json: String, time: Double): Bitmap {
        val rgba = Pixels.toRgba(bmp)
        val out = Native.render(
            rgba,
            bmp.width,
            bmp.height,
            json,
            time,
            state.lutHandle,
            state.value("lut.strength"),
        )
        return Pixels.fromRgba(out, bmp.width, bmp.height)
    }

    /** 导出视频时逐帧调用：几何合成 + 调色，返回 RGBA8。 */
    fun renderTimelineFrame(src: Bitmap, json: String, time: Double, outW: Int, outH: Int): ByteArray {
        val info = Native.geometryInfo(video.width, video.height, src.width, src.height, json)
        val composed = composeFrame(src, info, outW, outH)
        composed.setHasAlpha(false)
        val rgba = Pixels.toRgba(composed)
        composed.recycle()
        return Native.render(
            rgba,
            outW,
            outH,
            json,
            time,
            state.lutHandle,
            state.value("lut.strength"),
        )
    }

    /** 某一时刻的预览画布尺寸（导出用）。 */
    fun canvasSize(json: String): Pair<Int, Int> {
        val info = Native.geometryInfo(
            video.width.coerceAtLeast(2),
            video.height.coerceAtLeast(2),
            video.width.coerceAtLeast(2),
            video.height.coerceAtLeast(2),
            json,
        )
        return evenSize(info[4], info[5], 100_000)
    }

    fun outputSize(): Pair<Int, Int>? {
        val json = state.paramsJson()
        if (video.isActive) {
            if (video.width <= 0) return null
            return canvasSize(json)
        }
        val src = previewSource ?: return null
        val info = Native.geometryInfo(src.width, src.height, src.width, src.height, json)
        return info[4] to info[5]
    }

    fun decoderFor(clip: Clip): ClipDecoder? {
        decoders[clip.id]?.let { return it }
        return try {
            ClipDecoder(context, clip.uri).also { decoders[clip.id] = it }
        } catch (t: Throwable) {
            message = "打开视频失败：${t.message}"
            null
        }
    }

    private fun closeDecoders() {
        decoders.values.forEach { it.close() }
        decoders.clear()
    }

    // ---------------- 导出 ----------------

    /** 图片：用原始分辨率渲染并写入相册 `Pictures/Chroma`。 */
    suspend fun exportImage(): String? {
        val src = imageSource ?: run {
            message = "先打开一张照片"
            return null
        }
        if (!Native.loaded) {
            message = "调色内核未加载，无法导出"
            return null
        }
        val json = state.paramsJson()
        val name = "Chroma_" + stamp() + ".jpg"
        return withContext(worker) {
            val graded = try {
                val cropped = cropPad(src, json)
                val out = grade(cropped, json, -1.0)
                if (cropped !== src) cropped.recycle()
                out
            } catch (t: Throwable) {
                message = "渲染失败：${t.message}"
                return@withContext null
            }
            val saved = runCatching { saveImage(graded, name) }.getOrElse { t ->
                message = "写入相册失败：${t.message}"
                null
            }
            if (saved != null) message = "已保存到相册 Pictures/Chroma"
            saved
        }
    }

    /** 视频：按时间轴逐帧调色后编码，结果写入相册 `Movies/Chroma`。 */
    suspend fun exportVideo() {
        if (!video.isActive) {
            message = "先添加视频片段"
            return
        }
        if (!Native.loaded) {
            message = "调色内核未加载，无法导出"
            return
        }
        if (exporting) return
        exporting = true
        exportProgress = 0f
        var tmp: File? = null
        val exporter = VideoExporter(context, this, state, video)
        try {
            tmp = withContext(Dispatchers.IO) {
                exporter.export { p -> exportProgress = p }
            }
            val where = withContext(Dispatchers.IO) { saveVideo(tmp, "Chroma_" + stamp() + ".mp4") }
            message = "已导出到 $where" + (exporter.note?.let { "（$it）" } ?: "")
        } catch (c: CancellationException) {
            throw c
        } catch (t: Throwable) {
            message = "导出失败：${t.message}"
        } finally {
            tmp?.delete()
            exporting = false
            exportProgress = 0f
        }
    }

    // ---------------- 文件 ----------------

    /** 载入 `.cube`；失败时保留原 LUT。 */
    suspend fun loadLut(uri: Uri) {
        val text = withContext(Dispatchers.IO) { readText(uri) } ?: run {
            message = "读取 LUT 文件失败"
            return
        }
        val handle = runCatching {
            withContext(Dispatchers.IO) { Native.loadLut(text) }
        }.getOrElse { t ->
            message = "LUT 载入失败：${t.message}"
            return
        }
        if (handle == 0L) {
            message = "LUT 载入失败"
            return
        }
        val label = Native.lutLabel(handle)
        state.setLut(uri.toString(), displayName(uri), handle, label)
        message = "已载入 LUT：${displayName(uri)}（$label）"
        renderPreview()
    }

    suspend fun clearLut() {
        state.clearLut()
        state.touch()
        renderPreview()
    }

    suspend fun savePreset(uri: Uri) {
        val json = state.paramsJson()
        val ok = withContext(Dispatchers.IO) {
            runCatching {
                context.contentResolver.openOutputStream(uri, "wt")?.use {
                    it.write(json.toByteArray())
                } ?: error("无法写入文件")
            }.isSuccess
        }
        message = if (ok) "预设已保存" else "预设保存失败"
    }

    /** 载入预设：`.json` 为完整工程，其余按 Lightroom `.xmp` 解析。 */
    suspend fun loadPreset(uri: Uri) {
        val text = withContext(Dispatchers.IO) { readText(uri) } ?: run {
            message = "读取预设文件失败"
            return
        }
        val json = if (text.trimStart().startsWith("{")) {
            text
        } else {
            runCatching { Native.fromXmp(text) }.getOrElse { t ->
                message = "载入 Lightroom 预设失败：${t.message}"
                return
            }
        }
        withContext(Dispatchers.Main) {
            state.load(json)
            message = "已载入预设"
        }
        reloadLutFromPreset()
        renderPreview()
    }

    suspend fun saveXmp(uri: Uri) {
        val text = runCatching {
            Native.toXmp(state.paramsJson(), "Chroma")
        }.getOrElse { t ->
            message = "生成 XMP 失败：${t.message}"
            return
        }
        val ok = withContext(Dispatchers.IO) {
            runCatching {
                context.contentResolver.openOutputStream(uri, "wt")?.use {
                    it.write(text.toByteArray())
                } ?: error("无法写入文件")
            }.isSuccess
        }
        message = if (ok) "已导出 Lightroom 预设" else "XMP 保存失败"
    }

    /** 预设里记录的 LUT 路径若还能读，就重新载入句柄。 */
    private suspend fun reloadLutFromPreset() {
        val path = state.lut.path
        val name = state.lut.name
        if (path.isBlank()) {
            state.dropLutHandle()
            return
        }
        val text = runCatching {
            withContext(Dispatchers.IO) { readText(Uri.parse(path)) }
        }.getOrNull()
        if (text == null) {
            state.dropLutHandle()
            message = "预设里的 LUT 无法读取：$name"
            return
        }
        val handle = runCatching {
            withContext(Dispatchers.IO) { Native.loadLut(text) }
        }.getOrNull() ?: 0L
        if (handle != 0L) {
            state.setLut(path, name, handle, Native.lutLabel(handle))
        } else {
            state.dropLutHandle()
        }
    }

    /** 关闭解码器（Activity 销毁时调用）。 */
    fun close() {
        closeDecoders()
        video.thumbs.values.forEach { it.recycle() }
    }

    // ---------------- 图片解码 / 保存 ----------------

    /** 读图：API 28+ 用 ImageDecoder（自动处理 EXIF 方向），更老的走 BitmapFactory。 */
    private fun decode(uri: Uri): Bitmap? {
        val resolver = context.contentResolver
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(resolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    val longEdge = max(info.size.width, info.size.height)
                    if (longEdge > EXPORT_MAX) {
                        val s = EXPORT_MAX.toFloat() / longEdge
                        decoder.setTargetSize(
                            (info.size.width * s).roundToInt().coerceAtLeast(1),
                            (info.size.height * s).roundToInt().coerceAtLeast(1),
                        )
                    }
                }
            } else {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                if (bounds.outWidth <= 0) return null
                var sample = 1
                while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= EXPORT_MAX) sample *= 2
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = sample
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            }
        } catch (t: Throwable) {
            null
        }
    }

    private fun scaleTo(src: Bitmap, maxEdge: Int): Bitmap {
        val longEdge = max(src.width, src.height)
        if (longEdge <= maxEdge) return src
        val s = maxEdge.toFloat() / longEdge
        return Bitmap.createScaledBitmap(
            src,
            (src.width * s).roundToInt().coerceAtLeast(1),
            (src.height * s).roundToInt().coerceAtLeast(1),
            true,
        )
    }

    private fun saveImage(bmp: Bitmap, name: String): String? {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Chroma")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: return null
        resolver.openOutputStream(uri)?.use { out ->
            if (!bmp.compress(Bitmap.CompressFormat.JPEG, 95, out)) return null
        } ?: return null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
        }
        return name
    }

    /** 把编码好的 mp4 写进相册，返回给用户看的位置说明。 */
    private fun saveVideo(src: File, name: String): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, name)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/Chroma")
                put(MediaStore.Video.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: error("无法创建视频条目")
            resolver.openOutputStream(uri)?.use { out ->
                src.inputStream().use { it.copyTo(out) }
            } ?: error("无法写入视频")
            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return "相册 Movies/Chroma"
        }
        // API 26–28 没有分区存储，写到应用自己的外部目录，免去存储权限。
        val dir = File(context.getExternalFilesDir(null) ?: context.filesDir, "Chroma")
        dir.mkdirs()
        val dst = File(dir, name)
        src.inputStream().use { input -> dst.outputStream().use { input.copyTo(it) } }
        return dst.absolutePath
    }

    private fun readText(uri: Uri): String? = try {
        context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
    } catch (t: Throwable) {
        null
    }

    private fun displayName(uri: Uri): String {
        val resolver = context.contentResolver
        return try {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            } ?: uri.lastPathSegment ?: "未命名"
        } catch (t: Throwable) {
            uri.lastPathSegment ?: "未命名"
        }
    }

    private fun stamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    private companion object {
        /** 图片预览长边，直接影响滑块响应速度。 */
        const val PREVIEW_MAX_IMAGE = 1080

        /** 视频预览长边；逐帧解码 + 调色，压小一点保证流畅。 */
        const val PREVIEW_MAX_VIDEO = 720

        /** 导出图长边上限，兼顾清晰度与手机内存。 */
        const val EXPORT_MAX = 3072
    }
}
