package com.chroma.app

import android.os.SystemClock
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.item
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.Locale
import kotlin.math.roundToInt

/** 与 Rust 端 `ASPECT_PRESETS` 一一对应，最后一项为自定义比例。 */
val ASPECT_PRESETS = listOf("原始", "16:9", "9:16", "1:1", "4:5", "2.35:1", "自定义")

/** 额外页面：蒙版、裁切、预设，排在滑块面板之后。 */
private val EXTRA_TABS = listOf("蒙版", "裁切", "预设")

/**
 * 主界面：上方预览与时间轴，下方面板（滑块 + 蒙版 + 裁切 + 预设）。
 * 参数改动后自动重渲染，视频按播放头逐帧刷新。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChromaScreen(
    panels: List<Panel>,
    state: GradeState,
    editor: Editor,
    onPickImage: () -> Unit,
    onAddVideo: () -> Unit,
    onExport: () -> Unit,
    onPickLut: () -> Unit,
    onSavePreset: () -> Unit,
    onLoadPreset: () -> Unit,
    onSaveXmp: () -> Unit,
) {
    var page by remember { mutableIntStateOf(0) }
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val video = editor.video

    // 参数 / 时间轴 / 播放头变化后重算预览；播放中由下面的循环驱动。
    LaunchedEffect(
        editor.previewSource,
        video.isActive,
        state.version,
        video.revision,
        video.playhead,
    ) {
        if (!video.isActive && editor.previewSource == null) return@LaunchedEffect
        if (video.playing) return@LaunchedEffect
        delay(60)
        editor.renderPreview()
    }

    // 视频播放：约 30fps 推进播放头，到结尾回到开头。
    LaunchedEffect(video.playing) {
        if (!video.playing) return@LaunchedEffect
        while (video.playing) {
            val started = SystemClock.uptimeMillis()
            editor.renderPreview()
            val total = video.total
            if (total > 0.0) {
                val next = video.playhead + 1.0 / 30.0
                video.playhead = if (next >= total) 0.0 else next
            }
            val cost = SystemClock.uptimeMillis() - started
            delay((33 - cost).coerceAtLeast(1))
        }
    }

    LaunchedEffect(editor.message) {
        val msg = editor.message ?: return@LaunchedEffect
        editor.message = null
        snackbar.showSnackbar(msg)
    }

    Scaffold(
        containerColor = ChromaTheme.Bg,
        snackbarHost = { SnackbarHost(snackbar) },
        topBar = {
            TopAppBar(
                title = { Text("Chroma 调色", fontWeight = FontWeight.SemiBold, fontSize = 17.sp) },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF0D0D0D),
                    titleContentColor = ChromaTheme.Text,
                ),
                actions = {
                    TextButton(onClick = onPickImage) { Text("照片") }
                    TextButton(onClick = onAddVideo) { Text("视频") }
                    TextButton(onClick = onExport, enabled = !editor.exporting) { Text("导出") }
                    TextButton(onClick = { state.reset() }, enabled = state.isEdited()) {
                        Text("重置")
                    }
                },
            )
        },
    ) { padding ->
        Column(Modifier.padding(padding).fillMaxSize()) {
            PreviewArea(
                editor = editor,
                onPickImage = onPickImage,
                onAddVideo = onAddVideo,
                modifier = Modifier.fillMaxWidth().weight(1f),
            )
            if (video.isActive) {
                Timeline(editor = editor, onAddVideo = onAddVideo)
            }
            if (editor.exporting) {
                LinearProgressIndicator(
                    progress = { editor.exportProgress },
                    modifier = Modifier.fillMaxWidth(),
                    color = ChromaTheme.Accent,
                )
            }
            PanelTabs(
                titles = panels.map { it.title } + EXTRA_TABS,
                selected = page,
                onSelect = { page = it },
            )
            Box(Modifier.fillMaxWidth().weight(0.95f)) {
                val panel = panels.getOrNull(page)
                when {
                    panel != null -> SliderPage(panel, state)
                    page == panels.size -> MaskPage(state, editor)
                    page == panels.size + 1 -> CropPage(state, editor)
                    page == panels.size + 2 -> PresetPage(
                        state = state,
                        editor = editor,
                        onPickLut = onPickLut,
                        onSavePreset = onSavePreset,
                        onLoadPreset = onLoadPreset,
                        onSaveXmp = onSaveXmp,
                        onClearLut = { scope.launch { editor.clearLut() } },
                    )
                    else -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Text("面板数据缺失", color = ChromaTheme.Mute)
                    }
                }
            }
        }
    }
}

@Composable
private fun PreviewArea(
    editor: Editor,
    onPickImage: () -> Unit,
    onAddVideo: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val video = editor.video
    Box(modifier.background(Color.Black), contentAlignment = Alignment.Center) {
        val bmp = editor.preview
        if (bmp != null) {
            Image(
                bitmap = bmp.asImageBitmap(),
                contentDescription = "调色预览",
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit,
            )
        } else {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("还没有素材", color = ChromaTheme.Mute, fontSize = 14.sp)
                Row {
                    TextButton(onClick = onPickImage) { Text("选择照片") }
                    TextButton(onClick = onAddVideo) { Text("添加视频") }
                }
            }
        }
        if (video.isActive) {
            Row(
                modifier = Modifier.align(Alignment.BottomStart)
                    .padding(8.dp)
                    .clip(RoundedCornerShape(50))
                    .background(Color(0x99000000))
                    .padding(horizontal = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                TextButton(onClick = { video.playing = !video.playing }) {
                    Text(if (video.playing) "暂停" else "播放", fontSize = 12.sp)
                }
                Text(
                    "${timeText(video.playhead)} / ${timeText(video.total)}",
                    color = ChromaTheme.Mute,
                    fontSize = 12.sp,
                    modifier = Modifier.padding(end = 8.dp),
                )
            }
        }
        if (editor.rendering) {
            CircularProgressIndicator(
                modifier = Modifier.align(Alignment.TopEnd).padding(12.dp).size(18.dp),
                color = ChromaTheme.Accent,
                strokeWidth = 2.dp,
            )
        }
    }
}

/** 时间轴：片段缩略图 + 选中片段的入出点。 */
@Composable
private fun Timeline(editor: Editor, onAddVideo: () -> Unit) {
    val video = editor.video
    Column(
        Modifier.fillMaxWidth().background(ChromaTheme.Panel)
            .padding(horizontal = 12.dp, vertical = 6.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("时间轴", color = ChromaTheme.Text, fontSize = 13.sp)
            Box(Modifier.weight(1f))
            TextButton(onClick = onAddVideo) { Text("添加", fontSize = 12.sp) }
            TextButton(onClick = { editor.splitClip() }) { Text("剪开", fontSize = 12.sp) }
            TextButton(
                onClick = { editor.removeSelectedClip() },
                enabled = video.selected in video.clips.indices,
            ) { Text("删除", fontSize = 12.sp) }
        }
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            var start = 0.0
            video.clips.forEachIndexed { index, clip ->
                val on = index == video.selected
                val startAt = start
                start += clip.durationSec
                Column(
                    Modifier
                        .width(84.dp)
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (on) ChromaTheme.Accent.copy(alpha = 0.22f) else Color(0xFF1E1E1E))
                        .border(
                            width = if (on) 1.dp else 0.dp,
                            color = if (on) ChromaTheme.Accent else Color.Transparent,
                            shape = RoundedCornerShape(6.dp),
                        )
                        .clickable {
                            video.selected = index
                            editor.seekTo(startAt)
                        }
                        .padding(4.dp),
                ) {
                    val thumb = video.thumbs[clip.id]
                    Box(
                        Modifier.fillMaxWidth().height(44.dp).background(Color.Black),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (thumb != null) {
                            Image(
                                bitmap = thumb.asImageBitmap(),
                                contentDescription = clip.name,
                                modifier = Modifier.fillMaxSize(),
                                contentScale = ContentScale.Crop,
                            )
                        } else {
                            Text("片段 ${index + 1}", color = ChromaTheme.Mute, fontSize = 10.sp)
                        }
                    }
                    Text(
                        "${"%.1f".format(Locale.US, clip.durationSec)}s",
                        color = ChromaTheme.Mute,
                        fontSize = 10.sp,
                        modifier = Modifier.padding(top = 2.dp),
                    )
                }
            }
        }

        val index = video.selected
        val clip = video.clips.getOrNull(index)
        if (clip != null) {
            val dur = clip.durationUs / 1_000_000.0
            ParamSlider(
                label = "入点",
                value = (clip.inUs / 1_000_000.0).toFloat(),
                min = 0f,
                max = (dur - 0.1).coerceAtLeast(0.1).toFloat(),
                step = 0.05f,
                suffix = "s",
            ) { value ->
                editor.trimClip(index, value.toDouble(), clip.outUs / 1_000_000.0)
            }
            ParamSlider(
                label = "出点",
                value = (clip.outUs / 1_000_000.0).toFloat(),
                min = (clip.inUs / 1_000_000.0 + 0.1).toFloat(),
                max = dur.toFloat(),
                step = 0.05f,
                suffix = "s",
            ) { value ->
                editor.trimClip(index, clip.inUs / 1_000_000.0, value.toDouble())
            }
        }
    }
}

@Composable
private fun PanelTabs(titles: List<String>, selected: Int, onSelect: (Int) -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(ChromaTheme.Panel)
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 10.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        titles.forEachIndexed { index, title ->
            val on = index == selected
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(if (on) ChromaTheme.Accent.copy(alpha = 0.22f) else Color.Transparent)
                    .clickable { onSelect(index) }
                    .padding(horizontal = 14.dp, vertical = 6.dp),
            ) {
                Text(
                    title,
                    color = if (on) ChromaTheme.Text else ChromaTheme.Mute,
                    fontSize = 13.sp,
                )
            }
        }
    }
}

@Composable
private fun SliderPage(panel: Panel, state: GradeState) {
    LazyColumn(
        Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 16.dp),
    ) {
        items(panel.controls, key = { it.key }) { control ->
            ControlRow(
                control = control,
                value = state.value(control.key),
                onChange = { state.set(control.key, it) },
                onReset = { state.resetOne(control.key) },
            )
        }
    }
}

@Composable
private fun MaskPage(state: GradeState, editor: Editor) {
    val video = editor.video
    LazyColumn(
        Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 16.dp),
    ) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = { state.addMask() }) { Text("新建蒙版") }
                Text(
                    if (video.isActive) "每个蒙版只在设定区间内生效" else "图片：蒙版对整幅画面生效",
                    color = ChromaTheme.Mute,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(start = 10.dp),
                )
            }
        }
        itemsIndexed(state.masks) { index, mask ->
            MaskCard(index, mask, state) { state.removeMask(index) }
        }
    }
}

@Composable
private fun MaskCard(
    index: Int,
    mask: MaskItem,
    state: GradeState,
    onRemove: () -> Unit,
) {
    var open by remember(index) { mutableStateOf(index == state.masks.lastIndex) }
    Column(
        Modifier.fillMaxWidth()
            .padding(top = 8.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(ChromaTheme.Panel)
            .padding(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(mask.name, color = ChromaTheme.Text, fontSize = 13.sp)
            Box(Modifier.weight(1f))
            Switch(
                checked = mask.enabled,
                onCheckedChange = { state.updateMask(index, mask.copy(enabled = it)) },
            )
            TextButton(onClick = { open = !open }) { Text(if (open) "收起" else "编辑", fontSize = 12.sp) }
            TextButton(onClick = onRemove) { Text("删除", fontSize = 12.sp) }
        }
        if (!open) return@Column

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Chip("线性", !mask.radial) { state.updateMask(index, mask.copy(radial = false)) }
            Chip("径向", mask.radial) { state.updateMask(index, mask.copy(radial = true)) }
            Chip(if (mask.invert) "反向：开" else "反向：关", mask.invert) {
                state.updateMask(index, mask.copy(invert = !mask.invert))
            }
        }

        Text(
            "生效区间 ${timeText(mask.start)} – ${if (mask.end <= mask.start) "结尾" else timeText(mask.end)}",
            color = ChromaTheme.Mute,
            fontSize = 11.sp,
            modifier = Modifier.padding(top = 6.dp),
        )
        ParamSlider("起点", mask.start.toFloat(), 0f, 600f, 0.1f, "s") {
            state.updateMask(index, mask.copy(start = it.toDouble()))
        }
        ParamSlider("终点（0 = 到结尾）", mask.end.toFloat(), 0f, 600f, 0.1f, "s") {
            state.updateMask(index, mask.copy(end = it.toDouble()))
        }

        if (mask.radial) {
            ParamSlider("中心 X", mask.cx, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(cx = it))
            }
            ParamSlider("中心 Y", mask.cy, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(cy = it))
            }
            ParamSlider("半径 X", mask.rx, 0.02f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(rx = it))
            }
            ParamSlider("半径 Y", mask.ry, 0.02f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(ry = it))
            }
            ParamSlider("角度", mask.angle, -180f, 180f, 1f, "°") {
                state.updateMask(index, mask.copy(angle = it))
            }
            ParamSlider("羽化", mask.feather, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(feather = it))
            }
        } else {
            ParamSlider("起点 X", mask.x0, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(x0 = it))
            }
            ParamSlider("起点 Y", mask.y0, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(y0 = it))
            }
            ParamSlider("终点 X", mask.x1, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(x1 = it))
            }
            ParamSlider("终点 Y", mask.y1, 0f, 1f, 0.01f) {
                state.updateMask(index, mask.copy(y1 = it))
            }
        }

        Text(
            "局部修正",
            color = ChromaTheme.Text,
            fontSize = 12.sp,
            modifier = Modifier.padding(top = 8.dp),
        )
        ParamSlider("曝光", mask.exposure, -5f, 5f, 0.05f, " EV") {
            state.updateMask(index, mask.copy(exposure = it))
        }
        ParamSlider("对比度", mask.contrast, -100f, 100f, 1f) {
            state.updateMask(index, mask.copy(contrast = it))
        }
        ParamSlider("高光", mask.highlights, -100f, 100f, 1f) {
            state.updateMask(index, mask.copy(highlights = it))
        }
        ParamSlider("阴影", mask.shadows, -100f, 100f, 1f) {
            state.updateMask(index, mask.copy(shadows = it))
        }
        ParamSlider("饱和度", mask.saturation, -100f, 100f, 1f) {
            state.updateMask(index, mask.copy(saturation = it))
        }
        ParamSlider("清晰度", mask.clarity, -100f, 100f, 1f) {
            state.updateMask(index, mask.copy(clarity = it))
        }
    }
}

@Composable
private fun CropPage(state: GradeState, editor: Editor) {
    val g = state.geometry
    LazyColumn(
        Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 16.dp),
    ) {
        item {
            Text("画面比例", color = ChromaTheme.Text, fontSize = 13.sp)
        }
        item {
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                ASPECT_PRESETS.forEachIndexed { index, title ->
                    Chip(title, index == g.preset) {
                        state.setGeometry(g.copy(preset = index))
                    }
                }
            }
        }
        if (g.preset == 6) {
            item {
                ParamSlider("比例宽", g.customW, 1f, 100f, 1f) {
                    state.setGeometry(g.copy(customW = it))
                }
            }
            item {
                ParamSlider("比例高", g.customH, 1f, 100f, 1f) {
                    state.setGeometry(g.copy(customH = it))
                }
            }
        }
        item {
            val size = editor.outputSize()
            Text(
                if (size == null) "输出尺寸：—" else "输出尺寸：${size.first} × ${size.second}",
                color = ChromaTheme.Mute,
                fontSize = 11.sp,
                modifier = Modifier.padding(vertical = 4.dp),
            )
        }
        item { Text("裁切（比例，最大 45%）", color = ChromaTheme.Text, fontSize = 13.sp) }
        item {
            ParamSlider("左", g.left, 0f, 0.45f, 0.005f) {
                state.setGeometry(g.copy(left = it))
            }
        }
        item {
            ParamSlider("右", g.right, 0f, 0.45f, 0.005f) {
                state.setGeometry(g.copy(right = it))
            }
        }
        item {
            ParamSlider("上", g.top, 0f, 0.45f, 0.005f) {
                state.setGeometry(g.copy(top = it))
            }
        }
        item {
            ParamSlider("下", g.bottom, 0f, 0.45f, 0.005f) {
                state.setGeometry(g.copy(bottom = it))
            }
        }
        item {
            TextButton(onClick = { state.setGeometry(GeometryState()) }) { Text("重置裁切") }
        }
    }
}

@Composable
private fun PresetPage(
    state: GradeState,
    editor: Editor,
    onPickLut: () -> Unit,
    onSavePreset: () -> Unit,
    onLoadPreset: () -> Unit,
    onSaveXmp: () -> Unit,
    onClearLut: () -> Unit,
) {
    LazyColumn(
        Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 16.dp),
    ) {
        item { Text("预设", color = ChromaTheme.Text, fontSize = 13.sp) }
        item {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = onSavePreset) { Text("保存预设") }
                OutlinedButton(onClick = onLoadPreset) { Text("载入预设") }
            }
        }
        item {
            OutlinedButton(
                onClick = onSaveXmp,
                modifier = Modifier.padding(top = 6.dp),
            ) { Text("导出 Lightroom 预设 (.xmp)") }
        }
        item {
            Text(
                "预设为完整参数 JSON；.xmp 与桌面端、Lightroom 互通。",
                color = ChromaTheme.Mute,
                fontSize = 11.sp,
                modifier = Modifier.padding(vertical = 4.dp),
            )
        }
        item { Text("LUT", color = ChromaTheme.Text, fontSize = 13.sp) }
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = onPickLut) { Text("选择 .cube") }
                TextButton(onClick = onClearLut, enabled = state.lutHandle != 0L) {
                    Text("移除")
                }
            }
        }
        item {
            Text(
                if (state.lutHandle != 0L) {
                    "${state.lut.name} · ${state.lutLabel}"
                } else {
                    "未载入 LUT"
                },
                color = ChromaTheme.Mute,
                fontSize = 11.sp,
            )
        }
        if (state.lutHandle != 0L) {
            item {
                ParamSlider(
                    "LUT 强度",
                    state.value("lut.strength"),
                    0f,
                    100f,
                    1f,
                    "%",
                ) { state.set("lut.strength", it) }
            }
        }
        item {
            Text(
                "导出说明：H.264；音频沿用源片段（格式一致时直通，否则静音）；长边上限 1920。",
                color = ChromaTheme.Mute,
                fontSize = 10.sp,
                modifier = Modifier.padding(top = 8.dp),
            )
        }
        item {
            val size = editor.outputSize()
            Text(
                if (size == null) "" else "预计输出 ${size.first} × ${size.second}",
                color = ChromaTheme.Mute,
                fontSize = 10.sp,
            )
        }
    }
}

@Composable
private fun Chip(title: String, selected: Boolean, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(50))
            .background(if (selected) ChromaTheme.Accent.copy(alpha = 0.25f) else Color(0xFF1E1E1E))
            .clickable(onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 6.dp),
    ) {
        Text(
            title,
            color = if (selected) ChromaTheme.Text else ChromaTheme.Mute,
            fontSize = 12.sp,
        )
    }
}

@Composable
private fun ControlRow(
    control: Control,
    value: Float,
    onChange: (Float) -> Unit,
    onReset: () -> Unit,
) {
    Column(Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .pointerInput(control.key) { detectTapGestures(onDoubleTap = { onReset() }) }
                .padding(top = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(control.label, color = ChromaTheme.Text, fontSize = 13.sp)
            Text(
                text = formatValue(control, value),
                color = if (value == control.default) ChromaTheme.Mute else Color(0xFF6EA8FF),
                fontSize = 13.sp,
            )
        }
        Slider(
            value = value,
            onValueChange = { raw ->
                val snapped = (raw / control.step).roundToInt() * control.step
                onChange(snapped.coerceIn(control.min, control.max))
            },
            valueRange = control.min..control.max,
            colors = SliderDefaults.colors(
                thumbColor = ChromaTheme.Accent,
                activeTrackColor = ChromaTheme.Accent,
                inactiveTrackColor = Color(0xFF3A3A3A),
            ),
        )
    }
}

/** 通用参数滑块：标题 + 当前值 + 滑杆，双击标题无法复位，统一走 [onChange]。 */
@Composable
private fun ParamSlider(
    label: String,
    value: Float,
    min: Float,
    max: Float,
    step: Float,
    suffix: String = "",
    onChange: (Float) -> Unit,
) {
    Column(Modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().padding(top = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(label, color = ChromaTheme.Text, fontSize = 12.sp)
            Text(
                formatNumber(value, step) + suffix,
                color = Color(0xFF6EA8FF),
                fontSize = 12.sp,
            )
        }
        Slider(
            value = value.coerceIn(min, max),
            onValueChange = { raw ->
                val snapped = (raw / step).roundToInt() * step
                onChange(snapped.coerceIn(min, max))
            },
            valueRange = min..max,
            colors = SliderDefaults.colors(
                thumbColor = ChromaTheme.Accent,
                activeTrackColor = ChromaTheme.Accent,
                inactiveTrackColor = Color(0xFF3A3A3A),
            ),
        )
    }
}

private fun formatNumber(value: Float, step: Float): String =
    if (step >= 1f) value.roundToInt().toString() else String.format(Locale.US, "%.2f", value)

private fun formatValue(control: Control, value: Float): String = when {
    control.key == "basic.temp" -> "${value.roundToInt()} K"
    control.step >= 1f -> value.roundToInt().toString()
    else -> String.format(Locale.US, "%.2f", value)
}

private fun timeText(seconds: Double): String {
    val s = seconds.coerceAtLeast(0.0)
    val m = (s / 60.0).toInt()
    return if (m > 0) {
        String.format(Locale.US, "%d:%04.1f", m, s - m * 60.0)
    } else {
        String.format(Locale.US, "%.1fs", s)
    }
}
