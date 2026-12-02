//! 本地数据目录：预设素材库与项目列表都落在 `%APPDATA%\Ycolor` 下。
//!
//! - `presets/`：导入过的 Ycolor `.json` / Lightroom `.xmp` 预设原文件。
//!   目录本身就是素材库，每次启动扫描一遍即可，不需要额外的索引文件。
//! - `projects/<id>.json`：一个项目一个文件，包含项目名、素材库路径与时间轴。

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use ycolor_media::Project;
use serde::{Deserialize, Serialize};

/// 应用数据根目录，不存在时自动创建。
///
/// 改名前的版本用的是 `%APPDATA%\Chroma`：首次启动时整份复制到新目录，
/// 旧目录原样保留做兜底，用户已有的项目列表和预设不会丢。
pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("Ycolor");
    if !dir.is_dir() {
        let legacy = base.join("Chroma");
        if legacy.is_dir() && copy_dir(&legacy, &dir).is_err() {
            // 复制失败就直接沿用旧目录，宁可路径不统一也不能让数据消失。
            return legacy;
        }
    }
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// 递归复制目录（改名迁移用）。
fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &to)?;
        } else {
            std::fs::copy(entry.path(), &to)?;
        }
    }
    Ok(())
}

fn sub_dir(name: &str) -> PathBuf {
    let dir = data_dir().join(name);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub fn presets_dir() -> PathBuf {
    sub_dir("presets")
}

/// 安装器写入的自定义项目目录（放在程序同级的 `paths.json`）。
#[derive(Deserialize)]
struct PathsConfig {
    projects_dir: Option<String>,
}

/// 项目文件目录的覆盖顺序：环境变量 → 程序同级 paths.json → `%APPDATA%\Ycolor\projects`。
fn custom_projects_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("YCOLOR_PROJECTS_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    let exe = std::env::current_exe().ok()?;
    let text = std::fs::read_to_string(exe.parent()?.join("paths.json")).ok()?;
    let cfg: PathsConfig = serde_json::from_str(&text).ok()?;
    cfg.projects_dir
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

pub fn projects_dir() -> PathBuf {
    let dir = custom_projects_dir().unwrap_or_else(|| data_dir().join("projects"));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// 素材库里的一条预设。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedPreset {
    pub name: String,
    pub path: PathBuf,
    /// true = Lightroom `.xmp`，false = Ycolor `.json`。
    pub lr: bool,
}

fn file_ext(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// 扫描预设目录（按名称排序）。
pub fn list_presets() -> Vec<SavedPreset> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(presets_dir()) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let lr = match file_ext(&path).as_str() {
            "xmp" => true,
            "json" => false,
            _ => continue,
        };
        let name = file_stem(&path);
        if name.is_empty() {
            continue;
        }
        out.push(SavedPreset { name, path, lr });
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// 把外部预设拷进素材库；同名文件直接覆盖。返回入库后的条目。
pub fn import_preset(src: &Path) -> Result<SavedPreset, String> {
    let lr = match file_ext(src).as_str() {
        "xmp" => true,
        "json" => false,
        _ => return Err("只支持 .json / .xmp 预设".to_string()),
    };
    let name = file_stem(src);
    if name.is_empty() {
        return Err("预设文件名是空的".to_string());
    }
    let file_name = src
        .file_name()
        .ok_or_else(|| "预设路径无效".to_string())?
        .to_owned();
    let dst = presets_dir().join(file_name);
    if src != dst {
        std::fs::copy(src, &dst).map_err(|e| format!("复制预设失败：{e}"))?;
    }
    Ok(SavedPreset {
        name,
        path: dst,
        lr,
    })
}

pub fn delete_preset(preset: &SavedPreset) {
    let _ = std::fs::remove_file(&preset.path);
}

/// 一个项目文件的内容。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectFile {
    pub name: String,
    /// 素材库：导入过的视频/图片路径（从时间轴删掉也保留在这里）。
    pub media: Vec<String>,
    pub project: Project,
}

/// 首页列表用的一行摘要。
#[derive(Clone, Debug)]
pub struct ProjectEntry {
    pub id: String,
    pub name: String,
    pub clips: usize,
    pub media: usize,
    /// 最后修改时间（毫秒时间戳，0 = 未知）。
    pub modified: u128,
}

fn project_path(id: &str) -> PathBuf {
    projects_dir().join(format!("{id}.json"))
}

fn modified_ms(path: &Path) -> u128 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// 扫描项目目录，最近修改的排在前面。
pub fn list_projects() -> Vec<ProjectEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(projects_dir()) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if file_ext(&path) != "json" {
            continue;
        }
        let id = file_stem(&path);
        if id.is_empty() {
            continue;
        }
        let project = std::fs::read_to_string(&path)
            .ok()
            .map(|t| strip_bom(&t).to_string())
            .and_then(|t| serde_json::from_str::<ProjectFile>(&t).ok())
            .unwrap_or_default();
        let name = if project.name.trim().is_empty() {
            id.clone()
        } else {
            project.name.clone()
        };
        out.push(ProjectEntry {
            id,
            name,
            clips: project.project.clips.len(),
            media: project.media.len(),
            modified: modified_ms(&path),
        });
    }
    out.sort_by(|a, b| b.modified.cmp(&a.modified));
    out
}

/// 新建空项目，返回项目 id。
pub fn new_project(name: &str) -> Result<String, String> {
    let name = name.trim();
    let name = if name.is_empty() {
        "未命名项目".to_string()
    } else {
        name.to_string()
    };
    let id = format!(
        "p{}",
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    save_project(
        &id,
        &ProjectFile {
            name,
            ..Default::default()
        },
    )?;
    Ok(id)
}

/// 写项目文件：先写临时文件再替换，避免中途出错把工程写坏。
pub fn save_project(id: &str, file: &ProjectFile) -> Result<(), String> {
    let text = serde_json::to_string_pretty(file).map_err(|e| format!("序列化失败：{e}"))?;
    let path = project_path(id);
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("写入失败：{e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("保存失败：{e}"))
}

/// 去掉 UTF-8 BOM。
///
/// 用记事本等编辑器改过工程文件会带上 BOM，serde_json 不认，
/// 工程就会被当成空项目读出来（再自动保存等于把内容清空）。
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

pub fn load_project(id: &str) -> Result<ProjectFile, String> {
    let text = std::fs::read_to_string(project_path(id)).map_err(|e| format!("读取失败：{e}"))?;
    serde_json::from_str(strip_bom(&text)).map_err(|e| format!("不是有效的项目文件：{e}"))
}

pub fn delete_project(id: &str) -> Result<(), String> {
    std::fs::remove_file(project_path(id)).map_err(|e| format!("删除失败：{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_save_load_roundtrip() {
        let id = format!("test{}", std::process::id());
        let file = ProjectFile {
            name: "测试项目".into(),
            media: vec!["a.mp4".into()],
            ..Default::default()
        };
        save_project(&id, &file).unwrap();
        let back = load_project(&id).unwrap();
        assert_eq!(back.name, "测试项目");
        assert_eq!(back.media.len(), 1);
        assert!(list_projects().iter().any(|e| e.id == id));
        delete_project(&id).unwrap();
        assert!(load_project(&id).is_err());
    }

    /// 记事本改过的工程文件会带 BOM：必须还能正常读出片段，不能当成空项目。
    #[test]
    fn project_with_bom_still_loads() {
        let id = format!("bom{}", std::process::id());
        let file = ProjectFile {
            name: "带 BOM 的项目".into(),
            ..Default::default()
        };
        save_project(&id, &file).unwrap();
        let path = project_path(&id);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("\u{feff}{text}")).unwrap();
        assert_eq!(load_project(&id).unwrap().name, "带 BOM 的项目");
        assert!(list_projects().iter().any(|e| e.id == id && e.name == "带 BOM 的项目"));
        delete_project(&id).unwrap();
    }
}
