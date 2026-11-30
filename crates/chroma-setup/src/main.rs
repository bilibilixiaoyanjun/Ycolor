//! Chroma 一键安装程序。
//!
//! 载荷由 `build.rs` 打包：软件本体 + FFmpeg + FFprobe（deflate 压缩）。
//! 安装时可以选择软件目录和项目文件目录，装完写 `paths.json`、建桌面快捷方式。
//! 支持 `--silent` 静默安装，便于自动化验证。

// 发布版不要弹出控制台窗口：GUI 安装器双击启动时只显示安装界面。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

use eframe::egui;

/// build.rs 打好的压缩载荷。
const PAYLOAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/payload.bin"));

enum Msg {
    Progress(f32, String),
    Done,
    Failed(String),
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--silent") {
        let dir = arg_value(&args, "--dir").map(PathBuf::from);
        let projects = arg_value(&args, "--projects").map(PathBuf::from);
        let shortcuts = !args.iter().any(|a| a == "--no-shortcuts");
        let launch = !args.iter().any(|a| a == "--no-launch");
        return match install(dir, projects, shortcuts, launch, |_, _| {}) {
            Ok(()) => Ok(()),
            Err(e) => {
                eprintln!("安装失败：{e}");
                std::process::exit(1);
            }
        };
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([660.0, 360.0])
        .with_resizable(false);
    if let Some(icon) = app_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Ycolor 安装程序",
        options,
        Box::new(|cc| {
            install_cjk_font(&cc.egui_ctx);
            Ok(Box::new(SetupApp::new()))
        }),
    )
}

fn arg_value(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// 默认安装位置（上级目录）：`%LOCALAPPDATA%\Programs`。
///
/// 实际文件统一放进其下的 `Ycolor` 子文件夹，避免散落在用户选中的目录里。
fn default_install_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Programs")
}

/// 用户选的是上级目录：实际安装到其下的 `Ycolor` 文件夹。
///
/// 如果选的目录本身就叫 Ycolor（重装时常见），不再重复套一层。
fn install_root(chosen: &Path) -> PathBuf {
    let already = chosen
        .file_name()
        .map(|n| n.to_string_lossy().eq_ignore_ascii_case("Ycolor"))
        .unwrap_or(false);
    if already {
        chosen.to_path_buf()
    } else {
        chosen.join("Ycolor")
    }
}

/// 默认项目目录：`文档\Ycolor Projects`。
fn default_projects_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Documents")
        .join("Ycolor Projects")
}

/// 窗口/任务栏图标（`assets/ycolor.png`）。
fn app_icon() -> Option<egui::IconData> {
    let bytes = include_bytes!("../../../assets/ycolor.png");
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

/// 执行安装：解包 → 写配置 → 建快捷方式 →（可选）启动。
fn install(
    dir: Option<PathBuf>,
    projects: Option<PathBuf>,
    shortcuts: bool,
    launch: bool,
    mut progress: impl FnMut(f32, String),
) -> Result<(), String> {
    let dir = install_root(&dir.unwrap_or_else(default_install_dir));
    let projects = projects.unwrap_or_else(default_projects_dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建安装目录失败：{e}"))?;
    std::fs::create_dir_all(&projects).map_err(|e| format!("创建项目目录失败：{e}"))?;

    extract_payload(&dir, &mut progress)?;

    // 项目文件位置写进程序同级的 paths.json，应用启动时读取。
    let config = serde_json::json!({
        "projects_dir": projects.to_string_lossy(),
    });
    let text = serde_json::to_string_pretty(&config).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("paths.json"), text).map_err(|e| format!("写入配置失败：{e}"))?;

    let exe = dir.join("Ycolor.exe");
    if shortcuts {
        progress(0.95, "创建快捷方式…".to_string());
        create_shortcuts(&exe, &dir.join("ycolor.ico"), &dir)?;
    }
    progress(1.0, "安装完成".to_string());
    if launch {
        std::process::Command::new(&exe)
            .current_dir(&dir)
            .spawn()
            .map_err(|e| format!("启动 Ycolor 失败：{e}"))?;
    }
    Ok(())
}

/// 解包载荷到目标目录。
fn extract_payload(dir: &Path, progress: &mut impl FnMut(f32, String)) -> Result<(), String> {
    let mut off = 0usize;
    let mut index = 0usize;
    while off < PAYLOAD.len() {
        if off + 2 > PAYLOAD.len() {
            return Err("安装载荷损坏".to_string());
        }
        let name_len = u16::from_le_bytes([PAYLOAD[off], PAYLOAD[off + 1]]) as usize;
        off += 2;
        let name = std::str::from_utf8(&PAYLOAD[off..off + name_len])
            .map_err(|_| "安装载荷损坏".to_string())?
            .to_string();
        off += name_len;
        let raw_len = u64::from_le_bytes(PAYLOAD[off..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let comp_len = u64::from_le_bytes(PAYLOAD[off..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let comp = &PAYLOAD[off..off + comp_len];
        off += comp_len;

        progress(
            0.1 + 0.8 * index as f32 / 4.0,
            format!("正在安装 {name}…"),
        );
        let mut data = Vec::with_capacity(raw_len);
        flate2::read::DeflateDecoder::new(comp)
            .read_to_end(&mut data)
            .map_err(|e| format!("解压 {name} 失败：{e}"))?;
        if data.len() != raw_len {
            return Err(format!("{name} 解压长度不对"));
        }
        let out = dir.join(&name);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
        }
        std::fs::write(&out, &data).map_err(|e| format!("写入 {name} 失败：{e}"))?;
        index += 1;
    }
    Ok(())
}

/// 创建桌面与开始菜单快捷方式（走 WScript.Shell，尊重 OneDrive 重定向后的桌面路径）。
#[cfg(target_os = "windows")]
fn create_shortcuts(exe: &Path, icon: &Path, workdir: &Path) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let exe = exe.to_string_lossy().replace('\'', "''");
    let icon = icon.to_string_lossy().replace('\'', "''");
    let wd = workdir.to_string_lossy().replace('\'', "''");
    let script = format!(
        "$ws=New-Object -ComObject WScript.Shell; \
         $d=[Environment]::GetFolderPath('Desktop'); \
         $s=$ws.CreateShortcut((Join-Path $d 'Ycolor.lnk')); \
         $s.TargetPath='{exe}'; $s.WorkingDirectory='{wd}'; $s.IconLocation='{icon},0'; $s.Save(); \
         $p=[Environment]::GetFolderPath('Programs'); \
         $m=$ws.CreateShortcut((Join-Path $p 'Ycolor.lnk')); \
         $m.TargetPath='{exe}'; $m.WorkingDirectory='{wd}'; $m.IconLocation='{icon},0'; $m.Save();"
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("调用 PowerShell 失败：{e}"))?;
    if !out.status.success() {
        return Err(format!(
            "创建快捷方式失败：{}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn create_shortcuts(_exe: &Path, _icon: &Path, _workdir: &Path) -> Result<(), String> {
    Ok(())
}

/// 给 egui 挂中文字体（与主程序同一套查找顺序）。
fn install_cjk_font(ctx: &egui::Context) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tools").join("font.ttf"));
            candidates.push(dir.join("font.ttf"));
        }
    }
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    for name in ["simhei.ttf", "Deng.ttf", "msyh.ttc", "simsun.ttc"] {
        candidates.push(PathBuf::from(&windir).join("Fonts").join(name));
    }
    for path in candidates {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert("cjk".to_owned(), egui::FontData::from_owned(bytes));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            if let Some(list) = fonts.families.get_mut(&family) {
                list.insert(0, "cjk".to_owned());
            }
        }
        ctx.set_fonts(fonts);
        return;
    }
}

struct SetupApp {
    install_dir: String,
    projects_dir: String,
    shortcuts: bool,
    launch: bool,
    rx: Option<Receiver<Msg>>,
    progress: f32,
    status: String,
    done: bool,
    failed: Option<String>,
}

impl SetupApp {
    fn new() -> Self {
        Self {
            install_dir: default_install_dir().to_string_lossy().to_string(),
            projects_dir: default_projects_dir().to_string_lossy().to_string(),
            shortcuts: true,
            launch: true,
            rx: None,
            progress: 0.0,
            status: "选择位置后点击「开始安装」".to_string(),
            done: false,
            failed: None,
        }
    }

    fn start(&mut self) {
        if self.rx.is_some() || self.done {
            return;
        }
        let dir = PathBuf::from(self.install_dir.trim());
        let projects = PathBuf::from(self.projects_dir.trim());
        let shortcuts = self.shortcuts;
        let launch = self.launch;
        let (tx, rx) = channel::<Msg>();
        self.rx = Some(rx);
        self.failed = None;
        self.progress = 0.0;
        self.status = "准备安装…".to_string();
        std::thread::spawn(move || {
            let tx_progress = tx.clone();
            let mut progress = move |p: f32, text: String| {
                let _ = tx_progress.send(Msg::Progress(p, text));
            };
            match install(Some(dir), Some(projects), shortcuts, launch, &mut progress) {
                Ok(()) => {
                    let _ = tx.send(Msg::Done);
                }
                Err(e) => {
                    let _ = tx.send(Msg::Failed(e));
                }
            }
        });
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.rx else {
            return;
        };
        loop {
            match rx.try_recv() {
                Ok(Msg::Progress(p, text)) => {
                    self.progress = p;
                    self.status = text;
                    ctx.request_repaint();
                }
                Ok(Msg::Done) => {
                    self.progress = 1.0;
                    self.status = "安装完成，可以开始使用了".to_string();
                    self.done = true;
                    self.rx = None;
                    ctx.request_repaint();
                    break;
                }
                Ok(Msg::Failed(e)) => {
                    self.failed = Some(e.clone());
                    self.status = format!("安装失败：{e}");
                    self.rx = None;
                    ctx.request_repaint();
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.rx = None;
                    break;
                }
            }
        }
    }
}

impl eframe::App for SetupApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        let busy = self.rx.is_some();
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_space(10.0);
            ui.heading("Ycolor 安装程序");
            ui.label(
                egui::RichText::new("将安装软件本体、FFmpeg 组件，并创建桌面快捷方式。")
                    .size(12.0)
                    .color(egui::Color32::GRAY),
            );
            ui.add_space(14.0);

            let mut browsing = false;
            egui::Grid::new("paths")
                .num_columns(3)
                .spacing([8.0, 10.0])
                .show(ui, |ui| {
                    ui.label("安装位置（上级目录）");
                    ui.add_enabled(
                        !busy && !self.done,
                        egui::TextEdit::singleline(&mut self.install_dir).desired_width(420.0),
                    );
                    if ui.add_enabled(!busy && !self.done, egui::Button::new("浏览…")).clicked() {
                        browsing = true;
                    }
                    ui.end_row();

                    ui.label("项目文件位置");
                    ui.add_enabled(
                        !busy && !self.done,
                        egui::TextEdit::singleline(&mut self.projects_dir).desired_width(420.0),
                    );
                    if ui.add_enabled(!busy && !self.done, egui::Button::new("浏览…")).clicked() {
                        let picked = rfd::FileDialog::new()
                            .set_directory(&self.projects_dir)
                            .pick_folder();
                        if let Some(p) = picked {
                            self.projects_dir = p.to_string_lossy().to_string();
                        }
                    }
                    ui.end_row();
                });
            if browsing {
                let picked = rfd::FileDialog::new()
                    .set_directory(&self.install_dir)
                    .pick_folder();
                if let Some(p) = picked {
                    self.install_dir = p.to_string_lossy().to_string();
                }
            }

            let target = install_root(Path::new(self.install_dir.trim()));
            ui.label(
                egui::RichText::new(format!("实际安装目录：{}", target.display()))
                    .size(11.0)
                    .color(egui::Color32::GRAY),
            );

            ui.add_space(6.0);
            ui.add_enabled_ui(!busy && !self.done, |ui| {
                ui.checkbox(&mut self.shortcuts, "创建桌面和开始菜单快捷方式");
                ui.checkbox(&mut self.launch, "安装完成后启动 Ycolor");
            });
            ui.add_space(12.0);

            ui.horizontal(|ui| {
                let go = ui.add_enabled(
                    !busy && !self.done,
                    egui::Button::new(egui::RichText::new("开始安装").size(14.0))
                        .min_size(egui::vec2(120.0, 30.0)),
                );
                if go.clicked() {
                    self.start();
                }
                if self.done
                    && ui
                        .add(egui::Button::new("关闭").min_size(egui::vec2(90.0, 30.0)))
                        .clicked()
                {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.add_space(10.0);
            ui.add(egui::ProgressBar::new(self.progress).show_percentage());
            if let Some(e) = &self.failed {
                ui.colored_label(egui::Color32::from_rgb(220, 90, 90), e);
            } else {
                ui.label(egui::RichText::new(&self.status).size(12.0));
            }
        });
    }
}
