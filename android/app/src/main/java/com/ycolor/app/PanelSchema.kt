package com.ycolor.app

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/** 一条滑块控件，字段与 Rust 端 `ycolor_ui::JsonControl` 一一对应。 */
data class Control(
    val key: String,
    val label: String,
    val min: Float,
    val max: Float,
    val step: Float,
    val default: Float,
)

data class Panel(val title: String, val controls: List<Control>)

/**
 * 从 `assets/panels.json` 读取面板定义。
 * 该文件由 `cargo run -p ycolor-cli -- schema <path>` 生成，
 * 与 Windows 端共用同一份 Rust schema，避免两端 UI 漂移。
 */
object PanelSchema {
    fun load(json: String): List<Panel> {
        val root = JSONObject(json)
        val panels = root.getJSONArray("panels")
        return (0 until panels.length()).map { i ->
            val panel = panels.getJSONObject(i)
            val controls = panel.getJSONArray("controls")
            Panel(
                title = panel.getString("title"),
                controls = (0 until controls.length()).map { j ->
                    val c = controls.getJSONObject(j)
                    Control(
                        key = c.getString("key"),
                        label = c.getString("label"),
                        min = c.getDouble("min").toFloat(),
                        max = c.getDouble("max").toFloat(),
                        step = c.getDouble("step").toFloat(),
                        default = c.getDouble("default").toFloat(),
                    )
                },
            )
        }
    }
}

/** 裁切 + 画面比例，对应 Rust 端 `Geometry`。 */
data class GeometryState(
    val left: Float = 0f,
    val right: Float = 0f,
    val top: Float = 0f,
    val bottom: Float = 0f,
    /** 与 Rust 端 `Aspect::presets()` 的下标一致；6 表示自定义。 */
    val preset: Int = 0,
    val customW: Float = 16f,
    val customH: Float = 9f,
) {
    val isIdentity: Boolean
        get() = left == 0f && right == 0f && top == 0f && bottom == 0f && preset == 0
}

/** 已载入的 LUT（路径与显示名；强度走滑块 `lut.strength`）。 */
data class LutState(val path: String = "", val name: String = "")

/**
 * 一个时间节点蒙版：形状 + 时间区间 + 局部修正。
 * 字段与 Rust 端 `LocalAdjustment` 对应，坐标均为归一化的 [0,1] 图像空间。
 */
data class MaskItem(
    val name: String = "蒙版",
    val enabled: Boolean = true,
    /** 生效区间（秒）；`end <= start` 表示从 start 一直生效到结尾。 */
    val start: Double = 0.0,
    val end: Double = 0.0,
    /** false = 线性，true = 径向。 */
    val radial: Boolean = false,
    val x0: Float = 0.3f,
    val y0: Float = 0.5f,
    val x1: Float = 0.7f,
    val y1: Float = 0.5f,
    val cx: Float = 0.5f,
    val cy: Float = 0.5f,
    val rx: Float = 0.3f,
    val ry: Float = 0.3f,
    val angle: Float = 0f,
    val feather: Float = 0.5f,
    val invert: Boolean = false,
    val exposure: Float = 0f,
    val contrast: Float = 0f,
    val highlights: Float = 0f,
    val shadows: Float = 0f,
    val saturation: Float = 0f,
    val clarity: Float = 0f,
)

/**
 * 当前调色参数：滑块 + 蒙版 + 裁切 + LUT。
 *
 * `version` 每次变动自增，Compose 用它触发重绘调色预览。
 */
class GradeState(val panels: List<Panel>) {
    private val defaults: Map<String, Float> =
        panels.flatMap { it.controls }.associate { it.key to it.default }

    val values = mutableStateMapOf<String, Float>()

    val masks = mutableStateListOf<MaskItem>()

    var geometry by mutableStateOf(GeometryState())
        private set

    var lut by mutableStateOf(LutState())
        private set

    /** Rust 端 LUT 句柄，仅运行期有效；0 表示未载入。 */
    var lutHandle by mutableStateOf(0L)
        private set

    var lutLabel by mutableStateOf("")
        private set

    /** 参数版本号：任何一项改动都会自增，用来驱动预览重算。 */
    var version by mutableStateOf(0)
        private set

    init {
        reset()
    }

    fun value(key: String): Float = values[key] ?: defaults[key] ?: 0f

    fun set(key: String, value: Float) {
        if (values[key] == value) return
        values[key] = value
        version++
    }

    fun resetOne(key: String) = set(key, defaults[key] ?: 0f)

    fun reset() {
        values.clear()
        values.putAll(defaults)
        masks.clear()
        geometry = GeometryState()
        clearLut()
        version++
    }

    /** 是否有任何一项偏离默认值。 */
    fun isEdited(): Boolean =
        values.any { (k, v) -> abs((defaults[k] ?: 0f) - v) > 1e-4f } ||
            masks.isNotEmpty() || !geometry.isIdentity || lut.name.isNotEmpty()

    // ---- 蒙版 ----

    fun addMask() {
        masks.add(MaskItem(name = "蒙版 ${masks.size + 1}"))
        version++
    }

    fun updateMask(index: Int, mask: MaskItem) {
        if (index !in masks.indices) return
        masks[index] = mask
        version++
    }

    fun removeMask(index: Int) {
        if (index !in masks.indices) return
        masks.removeAt(index)
        version++
    }

    // ---- 裁切 / LUT ----

    fun setGeometry(value: GeometryState) {
        geometry = value
        version++
    }

    /** 记录一个已成功载入的 LUT；[handle] 为 Rust 返回的句柄。 */
    fun setLut(path: String, name: String, handle: Long, label: String) {
        lut = LutState(path, name)
        if (lutHandle != 0L) Native.freeLut(lutHandle)
        lutHandle = handle
        lutLabel = label
        if (value("lut.strength") <= 0f) values["lut.strength"] = 100f
        version++
    }

    fun clearLut() {
        if (lutHandle != 0L) Native.freeLut(lutHandle)
        lutHandle = 0L
        lutLabel = ""
        lut = LutState()
    }

    /**
     * 只释放运行期的 LUT 句柄，保留工程里记录的路径与名称。
     * 用于预设里写了 LUT 但文件已无法读取的场景。
     */
    fun dropLutHandle() {
        if (lutHandle != 0L) Native.freeLut(lutHandle)
        lutHandle = 0L
        lutLabel = ""
    }

    /** 外部直接改动了参数后，手动触发一次预览重算。 */
    fun touch() {
        version++
    }

    /**
     * 完整参数 JSON，结构就是 Rust 端 `GradeParams`：
     * 以默认值打底，写入滑块值，再补上蒙版 / 裁切 / LUT。
     */
    fun paramsJson(): String {
        val root = try {
            JSONObject(Native.defaultParamsJson())
        } catch (t: Throwable) {
            JSONObject()
        }
        for ((k, v) in values) setPath(root, k, v)

        val local = JSONArray()
        for (m in masks) local.put(maskJson(m))
        root.put("local", local)

        root.put(
            "geometry",
            JSONObject()
                .put(
                    "crop",
                    JSONObject()
                        .put("left", geometry.left.toDouble())
                        .put("right", geometry.right.toDouble())
                        .put("top", geometry.top.toDouble())
                        .put("bottom", geometry.bottom.toDouble()),
                )
                .put(
                    "aspect",
                    JSONObject()
                        .put("preset", geometry.preset)
                        .put("custom_w", geometry.customW.toDouble())
                        .put("custom_h", geometry.customH.toDouble()),
                ),
        )
        root.put(
            "lut",
            JSONObject()
                .put("path", lut.path)
                .put("name", lut.name)
                .put("strength", value("lut.strength").toDouble()),
        )
        return root.toString()
    }

    /** 从工程 / 预设 JSON 载入全部参数（未知字段忽略）。 */
    fun load(json: String) {
        val root = JSONObject(json)
        for (control in panels.flatMap { it.controls }) {
            values[control.key] = readPath(root, control.key) ?: control.default
        }

        masks.clear()
        val local = root.optJSONArray("local")
        if (local != null) {
            for (i in 0 until local.length()) {
                masks.add(maskFrom(local.getJSONObject(i)))
            }
        }

        val geom = root.optJSONObject("geometry")
        val crop = geom?.optJSONObject("crop")
        val aspect = geom?.optJSONObject("aspect")
        geometry = GeometryState(
            left = crop?.optDouble("left", 0.0)?.toFloat() ?: 0f,
            right = crop?.optDouble("right", 0.0)?.toFloat() ?: 0f,
            top = crop?.optDouble("top", 0.0)?.toFloat() ?: 0f,
            bottom = crop?.optDouble("bottom", 0.0)?.toFloat() ?: 0f,
            preset = aspect?.optInt("preset", 0) ?: 0,
            customW = aspect?.optDouble("custom_w", 16.0)?.toFloat() ?: 16f,
            customH = aspect?.optDouble("custom_h", 9.0)?.toFloat() ?: 9f,
        )

        val l = root.optJSONObject("lut")
        clearLut()
        lut = LutState(l?.optString("path").orEmpty(), l?.optString("name").orEmpty())
        version++
    }

    private fun setPath(root: JSONObject, key: String, value: Float) {
        val parts = key.split('.')
        var obj = root
        for (i in 0 until parts.size - 1) {
            obj = obj.optJSONObject(parts[i]) ?: JSONObject().also { obj.put(parts[i], it) }
        }
        obj.put(parts.last(), value.toDouble())
    }

    private fun readPath(root: JSONObject, key: String): Float? {
        var obj: JSONObject = root
        val parts = key.split('.')
        for (i in 0 until parts.size - 1) {
            obj = obj.optJSONObject(parts[i]) ?: return null
        }
        return if (obj.has(parts.last())) obj.optDouble(parts.last()).toFloat() else null
    }
}

/** 蒙版 → Rust `LocalAdjustment` JSON。 */
fun maskJson(m: MaskItem): JSONObject {
    val mask = if (m.radial) {
        JSONObject()
            .put("type", "radial")
            .put("cx", m.cx.toDouble())
            .put("cy", m.cy.toDouble())
            .put("rx", m.rx.toDouble())
            .put("ry", m.ry.toDouble())
            .put("angle_deg", m.angle.toDouble())
            .put("feather", m.feather.toDouble())
            .put("invert", m.invert)
    } else {
        JSONObject()
            .put("type", "linear")
            .put("x0", m.x0.toDouble())
            .put("y0", m.y0.toDouble())
            .put("x1", m.x1.toDouble())
            .put("y1", m.y1.toDouble())
            .put("invert", m.invert)
    }
    return JSONObject()
        .put("name", m.name)
        .put("enabled", m.enabled)
        .put("start", m.start)
        .put("end", m.end)
        .put("mask", mask)
        .put(
            "correction",
            JSONObject()
                .put("exposure", m.exposure.toDouble())
                .put("contrast", m.contrast.toDouble())
                .put("highlights", m.highlights.toDouble())
                .put("shadows", m.shadows.toDouble())
                .put("saturation", m.saturation.toDouble())
                .put("clarity", m.clarity.toDouble()),
        )
}

/** 兼容读取桌面端的工程 / 预设；画笔与栅格蒙版在手机上退化为线性。 */
private fun maskFrom(o: JSONObject): MaskItem {
    val mask = o.optJSONObject("mask") ?: JSONObject()
    val radial = mask.optString("type") == "radial"
    val c = o.optJSONObject("correction") ?: JSONObject()
    return MaskItem(
        name = o.optString("name", "蒙版"),
        enabled = o.optBoolean("enabled", true),
        start = o.optDouble("start", 0.0),
        end = o.optDouble("end", 0.0),
        radial = radial,
        x0 = mask.optDouble("x0", 0.3).toFloat(),
        y0 = mask.optDouble("y0", 0.5).toFloat(),
        x1 = mask.optDouble("x1", 0.7).toFloat(),
        y1 = mask.optDouble("y1", 0.5).toFloat(),
        cx = mask.optDouble("cx", 0.5).toFloat(),
        cy = mask.optDouble("cy", 0.5).toFloat(),
        rx = mask.optDouble("rx", 0.3).toFloat(),
        ry = mask.optDouble("ry", 0.3).toFloat(),
        angle = mask.optDouble("angle_deg", 0.0).toFloat(),
        feather = mask.optDouble("feather", 0.5).toFloat(),
        invert = mask.optBoolean("invert", false),
        exposure = c.optDouble("exposure", 0.0).toFloat(),
        contrast = c.optDouble("contrast", 0.0).toFloat(),
        highlights = c.optDouble("highlights", 0.0).toFloat(),
        shadows = c.optDouble("shadows", 0.0).toFloat(),
        saturation = c.optDouble("saturation", 0.0).toFloat(),
        clarity = c.optDouble("clarity", 0.0).toFloat(),
    )
}
