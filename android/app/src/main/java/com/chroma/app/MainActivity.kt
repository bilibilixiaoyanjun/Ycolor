package com.chroma.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.graphics.Color
import androidx.core.content.ContextCompat
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private lateinit var panels: List<Panel>
    private lateinit var state: GradeState
    private lateinit var editor: Editor

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        panels = loadPanels()
        state = GradeState(panels)
        editor = Editor(applicationContext, state)

        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = ChromaTheme.Accent,
                    background = ChromaTheme.Bg,
                    surface = ChromaTheme.Panel,
                ),
            ) {
                val scope = rememberCoroutineScope()

                // 系统相册选择器：Android 13+ 走 Photo Picker，更老的自动退回文件选择器。
                val pickImage = rememberLauncherForActivityResult(
                    ActivityResultContracts.PickVisualMedia(),
                ) { uri ->
                    if (uri != null) scope.launch { editor.openImage(uri) }
                }

                // 视频追加到时间轴末尾，可一次选多个。
                val pickVideos = rememberLauncherForActivityResult(
                    ActivityResultContracts.OpenMultipleDocuments(),
                ) { uris ->
                    if (uris.isNotEmpty()) scope.launch { editor.addVideos(uris) }
                }

                val pickLut = rememberLauncherForActivityResult(
                    ActivityResultContracts.OpenDocument(),
                ) { uri ->
                    if (uri != null) scope.launch { editor.loadLut(uri) }
                }

                val loadPreset = rememberLauncherForActivityResult(
                    ActivityResultContracts.OpenDocument(),
                ) { uri ->
                    if (uri != null) scope.launch { editor.loadPreset(uri) }
                }

                val savePreset = rememberLauncherForActivityResult(
                    ActivityResultContracts.CreateDocument("application/json"),
                ) { uri ->
                    if (uri != null) scope.launch { editor.savePreset(uri) }
                }

                val saveXmp = rememberLauncherForActivityResult(
                    ActivityResultContracts.CreateDocument("application/xml"),
                ) { uri ->
                    if (uri != null) scope.launch { editor.saveXmp(uri) }
                }

                // Android 9 及以下写相册需要存储权限。
                val askWrite = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestPermission(),
                ) { granted ->
                    if (granted) {
                        scope.launch { exportCurrent() }
                    } else {
                        editor.message = "没有存储权限，无法保存到相册"
                    }
                }

                ChromaScreen(
                    panels = panels,
                    state = state,
                    editor = editor,
                    onPickImage = {
                        pickImage.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
                        )
                    },
                    onAddVideo = { pickVideos.launch(arrayOf("video/*")) },
                    onExport = {
                        val needPermission = Build.VERSION.SDK_INT <= Build.VERSION_CODES.P &&
                            ContextCompat.checkSelfPermission(
                                this,
                                Manifest.permission.WRITE_EXTERNAL_STORAGE,
                            ) != PackageManager.PERMISSION_GRANTED
                        if (needPermission) {
                            askWrite.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                        } else {
                            scope.launch { exportCurrent() }
                        }
                    },
                    onPickLut = {
                        pickLut.launch(arrayOf("application/octet-stream", "text/plain", "*/*"))
                    },
                    onSavePreset = { savePreset.launch("chroma-preset.json") },
                    onLoadPreset = {
                        loadPreset.launch(
                            arrayOf("application/json", "application/xml", "text/xml", "*/*"),
                        )
                    },
                    onSaveXmp = { saveXmp.launch("chroma-preset.xmp") },
                )
            }
        }
    }

    override fun onDestroy() {
        if (::editor.isInitialized) editor.close()
        super.onDestroy()
    }

    /** 有时间轴就导出视频，否则导出当前照片。 */
    private suspend fun exportCurrent() {
        if (editor.video.isActive) editor.exportVideo() else editor.exportImage()
    }

    /**
     * 面板定义来自 `assets/panels.json`，由 Rust 端 `chroma-cli schema` 生成，
     * 与 Windows 端共用同一份 schema；生成前先给空列表，避免启动崩溃。
     */
    private fun loadPanels(): List<Panel> = try {
        assets.open("panels.json").bufferedReader().use { PanelSchema.load(it.readText()) }
    } catch (e: Exception) {
        emptyList()
    }
}

/** 与桌面端一致的深色配色。 */
object ChromaTheme {
    val Bg = Color(0xFF000000)
    val Panel = Color(0xFF141414)
    val Text = Color(0xFFECECEC)
    val Mute = Color(0xFF8A8A8A)
    val Accent = Color(0xFF3476E0)
}
