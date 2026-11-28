package com.chroma.app

/** Rust 调色内核的 JNI 入口（libchroma_android.so）。 */
object Native {
    /** 动态库是否加载成功；失败时界面会退化成「只显示原图」。 */
    val loaded: Boolean = try {
        System.loadLibrary("chroma_android")
        true
    } catch (t: Throwable) {
        false
    }

    /**
     * 对 RGBA8 像素跑一遍完整调色管线（含蒙版 / 时间节点 / LUT），返回新的 RGBA8。
     *
     * @param paramsJson 完整 `GradeParams` JSON，见 [GradeState.paramsJson]。
     * @param timeSeconds 项目时间轴秒数，负数表示图片（忽略蒙版时间区间）。
     * @param lutHandle [loadLut] 返回的句柄，0 表示不套用 LUT。
     * @param lutStrength 0–100。
     */
    external fun render(
        pixels: ByteArray,
        width: Int,
        height: Int,
        paramsJson: String,
        timeSeconds: Double,
        lutHandle: Long,
        lutStrength: Float,
    ): ByteArray

    /** 图片几何：裁切 + 比例补黑边（不缩放），返回新尺寸的 RGBA8。 */
    external fun cropPad(pixels: ByteArray, width: Int, height: Int, paramsJson: String): ByteArray

    /** 返回 `[裁切 x, y, 宽, 高, 画布宽, 画布高]`；画布按 base 尺寸算，裁切按 src 尺寸算。 */
    external fun geometryInfo(
        baseWidth: Int,
        baseHeight: Int,
        srcWidth: Int,
        srcHeight: Int,
        paramsJson: String,
    ): IntArray

    /** 默认参数 JSON（Rust 端 `GradeParams::default`）。 */
    external fun defaultParamsJson(): String

    /** 解析 `.cube` 文本，返回句柄；失败抛 `IllegalArgumentException`。 */
    external fun loadLut(text: String): Long

    external fun freeLut(handle: Long)

    /** LUT 的尺寸 / 类型说明，未载入时为空串。 */
    external fun lutLabel(handle: Long): String

    /** 导出 Lightroom `.xmp` 文本。 */
    external fun toXmp(paramsJson: String, name: String): String

    /** 解析 Lightroom `.xmp`，返回完整参数 JSON。 */
    external fun fromXmp(text: String): String
}
