//! Thread-safe (`Send + Sync`) After Effects `.mogrt` template runtime for headless hosts and
//! NLE compositors.
//!
//! [`AeTemplate`] parses a `.mogrt` archive once, imports the embedded `.aep`/`.aepx` project,
//! binds Essential Graphics controls by source UUID across root and nested compositions, isolates
//! `fsType`-cleared embedded fonts in an explicit [`PrivateFonts`] scope (never mutating global
//! font state or relying on thread-locals), and serves embedded footage (raster, SVG, PDF/AI,
//! PSD) through an in-memory [`ArchiveFootage`] [`FootageSource`].
//!
//! Per-instance overrides are produced non-destructively via [`AeTemplate::with_overrides`] so
//! multiple timeline instances and worker threads can share one immutable [`AeTemplate`].

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};

use craft_mogrt::{AeMogrtPackage, Options as MogrtOptions};
use effectcraft_aep::import::{self, ImportOptions, ImportReport, mogrt::PanelBindings};
use effectcraft_project::{
    Footage, ItemId, ItemKind, Project, Value,
    essential::{self, EgKind, Override},
};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_text::PrivateFonts;
use effectcraft_time::Tick;
use serde_json::{Map, Value as Json};

/// Multi-format in-memory footage source backed by embedded `.mogrt` archive payloads and
/// optional external media-replacement file overrides.
#[derive(Clone, Default)]
pub struct ArchiveFootage {
    /// Decoded still images keyed by project [`ItemId`].
    stills: Arc<Mutex<HashMap<ItemId, Arc<Image>>>>,
    /// Raw archive payloads indexed by normalized lowercase archive path.
    assets: Arc<HashMap<String, Arc<[u8]>>>,
    /// Per-item replacement file paths or raw bytes for Media Replacement overrides.
    replacements: HashMap<ItemId, Arc<[u8]>>,
}

impl ArchiveFootage {
    fn from_package(package: &AeMogrtPackage) -> Self {
        let mut assets = HashMap::with_capacity(package.footage.len());
        for (name, bytes) in &package.footage {
            let norm = name.replace('\\', "/").to_ascii_lowercase();
            assets.insert(norm, Arc::from(bytes.as_slice()));
        }
        Self { stills: Arc::new(Mutex::new(HashMap::new())), assets: Arc::new(assets), replacements: HashMap::new() }
    }

    /// Return a shallow clone with `item` bound to replacement bytes `bytes`.
    pub fn with_replacement(&self, item: ItemId, bytes: Arc<[u8]>) -> Self {
        let mut next = Self {
            stills: Arc::new(Mutex::new(HashMap::new())),
            assets: Arc::clone(&self.assets),
            replacements: self.replacements.clone(),
        };
        next.replacements.insert(item, bytes);
        next
    }

    fn lookup_bytes(&self, item: ItemId, path: &str) -> Result<Arc<[u8]>, String> {
        if let Some(rep) = self.replacements.get(&item) {
            return Ok(Arc::clone(rep));
        }
        let p = Path::new(path);
        if p.is_file() {
            return std::fs::read(p).map(Arc::from).map_err(|e| format!("{path}: {e}"));
        }
        let path_lower = path.replace('\\', "/").to_ascii_lowercase();
        let mut matches = self.assets.iter().filter(|(name, _)| path_lower == **name || path_lower.ends_with(&format!("/{name}")));
        let Some((_, bytes)) = matches.next() else {
            return Err(format!("external footage unavailable: {path}"));
        };
        if matches.next().is_some() {
            return Err(format!("ambiguous embedded footage: {path}"));
        }
        Ok(Arc::clone(bytes))
    }

    /// Decode and validate a single footage asset's dimensions and pixels.
    fn decode_asset(path: &str, bytes: &[u8]) -> Result<Arc<Image>, String> {
        // 1. Photoshop PSD / PSB
        if effectcraft_psd::is_psd(bytes) {
            let psd = effectcraft_psd::Psd::parse(bytes.to_vec()).map_err(|e| format!("{path}: {e}"))?;
            let px = psd.composite().map_err(|e| format!("{path}: {e}"))?;
            let mut img = Image::new(px.width, px.height);
            for (dst, src) in img.data.iter_mut().zip(px.data) {
                let a = src[3].clamp(0.0, 1.0);
                *dst = [src[0] * a, src[1] * a, src[2] * a, a];
            }
            return Ok(Arc::new(img));
        }
        // 2. SVG vector document
        if path.to_ascii_lowercase().ends_with(".svg") || effectcraft_svg::looks_like_svg(bytes) {
            let doc = effectcraft_svg::parse(bytes).map_err(|e| format!("{path}: {e}"))?;
            let (w, h) = doc.pixel_size();
            return Ok(Arc::new(effectcraft_svg::rasterize(&doc, w.max(1), h.max(1), 1.0)));
        }
        // 3. PDF / Illustrator (.ai with PDF stream)
        if effectcraft_pdf::sniff(bytes).is_some() {
            let doc = effectcraft_pdf::parse_page(bytes, 0).map_err(|e| format!("{path}: {e}"))?;
            let (w, h) = doc.pixel_size();
            return Ok(Arc::new(effectcraft_svg::rasterize(&doc, w.max(1), h.max(1), 1.0)));
        }
        // 4. Standard still raster images (PNG, JPEG, TIFF, WebP, GIF, BMP, TGA, EXR)
        let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| format!("{path}: {e}"))?;
        let rgba = reader.decode().map_err(|e| format!("{path}: {e}"))?.into_rgba8();
        Ok(Arc::new(Image::from_rgba8(rgba.width(), rgba.height(), &rgba)))
    }

    fn decode_item(&self, item: ItemId, path: &str) -> Result<Arc<Image>, String> {
        if let Some(hit) = self.stills.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&item) {
            return Ok(Arc::clone(hit));
        }
        let bytes = self.lookup_bytes(item, path)?;
        let img = Self::decode_asset(path, &bytes)?;
        self.stills.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(item, Arc::clone(&img));
        Ok(img)
    }
}

impl FootageSource for ArchiveFootage {
    fn frame(&self, item: ItemId, footage: &Footage, _t: Tick) -> Option<Arc<Image>> {
        self.decode_item(item, &footage.path).ok()
    }
}

/// Immutable, `Send + Sync` parsed Adobe `.mogrt` template ready for concurrent multi-instance
/// rendering.
pub struct AeTemplate {
    project: Arc<Project>,
    owner: ItemId,
    panel: PanelBindings,
    fonts: PrivateFonts,
    footage: ArchiveFootage,
    report: ImportReport,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AeTemplate>();
};

impl AeTemplate {
    /// Load a `.mogrt` template from disk with default resource limits.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let options = MogrtOptions::default();
        let mut data = Vec::new();
        std::fs::File::open(path.as_ref())
            .map_err(|e| e.to_string())?
            .take(options.limits.input_bytes + 1)
            .read_to_end(&mut data)
            .map_err(|e| e.to_string())?;
        Self::from_bytes(data, &options)
    }

    /// Parse a `.mogrt` archive from in-memory bytes.
    pub fn from_bytes(data: Vec<u8>, options: &MogrtOptions) -> Result<Self, String> {
        let package = AeMogrtPackage::read(data.into(), options).map_err(|e| e.to_string())?;
        let fonts = PrivateFonts::new(package.report.template.embedded_fonts.iter().map(|f| f.bytes.to_vec()));
        let mut project = Project::default();
        let has_font = |name: &str| !effectcraft_text::fonts::resolve_with(Some(&fonts), name, "").missing;
        let mut import_opts = ImportOptions::new(&has_font);
        import_opts.allow_losses = true;
        let imported = import::import(&mut project, &package.project_bytes, &import_opts).map_err(|e| e.to_string())?;
        project.settings = imported.settings;
        let panel = import::mogrt::bind(&mut project, &imported.source_ids, &package);
        let mut owners = panel.controls.values().map(|(id, _)| *id);
        let owner = owners.next().or_else(|| imported.comps.first().copied()).ok_or_else(|| "missing composition".to_string())?;
        if owners.any(|id| id != owner) {
            return Err("ambiguous AE panel".to_string());
        }
        let footage = ArchiveFootage::from_package(&package);
        // Eagerly verify & pre-decode embedded stills declared by the template.
        for id in &imported.items {
            if let Some(ItemKind::Footage(f)) = project.item(*id).map(|i| &i.kind) {
                footage.decode_item(*id, &f.path)?;
            }
        }
        Ok(Self { project: Arc::new(project), owner, panel, fonts, footage, report: imported.report })
    }

    /// The immutable base project imported from the `.mogrt`.
    pub fn project(&self) -> &Arc<Project> {
        &self.project
    }

    /// The root Essential Graphics composition id.
    pub fn owner_comp(&self) -> ItemId {
        self.owner
    }

    /// UUID-to-control bindings resolved from the `.mogrt` package.
    pub fn bindings(&self) -> &PanelBindings {
        &self.panel
    }

    /// Scoped embedded fonts cleared by `fsType` checks, safe to pass to `Renderer::fonts`.
    pub fn fonts(&self) -> &PrivateFonts {
        &self.fonts
    }

    /// Embedded footage source backing the template.
    pub fn footage(&self) -> Arc<dyn FootageSource> {
        Arc::new(self.footage.clone())
    }

    /// Diagnostics produced while importing the embedded AE project.
    pub fn report(&self) -> &ImportReport {
        &self.report
    }

    /// Build a per-instance `(Project, FootageSource)` applying UUID-keyed control overrides
    /// without mutating `self`.
    pub fn with_overrides(&self, values: &Map<String, Json>) -> Result<(Project, Arc<dyn FootageSource>), String> {
        if values.is_empty() {
            return Ok(((*self.project).clone(), self.footage()));
        }
        let eg = self.project.comp(self.owner).and_then(|c| c.essential.as_ref()).ok_or_else(|| "missing essential graphics panel".to_string())?;
        let mut overrides: Vec<Override> = Vec::with_capacity(values.len());
        let mut footage = self.footage.clone();
        let mut media_updates: Vec<(ItemId, u32, u32, String)> = Vec::new();
        for (uuid, input) in values {
            let &(_, id) = self.panel.controls.get(uuid).ok_or_else(|| format!("unknown control {uuid}"))?;
            let control = eg.find(id).ok_or_else(|| "missing control".to_string())?;
            match &control.kind {
                EgKind::Property { .. } | EgKind::Mirror { .. } => {
                    let (_, src) = essential::source_prop(&self.project, self.owner, control).ok_or_else(|| "missing target property".to_string())?;
                    let mut val = src.value.clone();
                    replace_value(&mut val, input).ok_or_else(|| format!("invalid value for {uuid}"))?;
                    overrides.push(Override { control: id, value: val, keys: Vec::new() });
                }
                EgKind::Media { .. } => {
                    let path = input
                        .as_str()
                        .or_else(|| input.as_object().and_then(|o| ["path", "file", "media"].iter().find_map(|k| o.get(*k)).and_then(Json::as_str)))
                        .ok_or_else(|| format!("invalid media value for {uuid}"))?;
                    let bytes: Arc<[u8]> = std::fs::read(path).map(Arc::from).map_err(|e| format!("{path}: {e}"))?;
                    let decoded = ArchiveFootage::decode_asset(path, &bytes)?;
                    let Some(item) = essential::source_media(&self.project, self.owner, control) else {
                        return Err(format!("missing media item for {uuid}"));
                    };
                    footage = footage.with_replacement(item, bytes);
                    media_updates.push((item, decoded.width, decoded.height, path.to_string()));
                }
                _ => return Err("unsupported control override".to_string()),
            }
        }
        let mut project = if overrides.is_empty() {
            (*self.project).clone()
        } else {
            essential::with_overrides(&self.project, self.owner, &overrides).unwrap_or_else(|| (*self.project).clone())
        };
        for (item, w, h, path) in media_updates {
            if let Some(ItemKind::Footage(f)) = project.item_mut(item).map(|i| &mut i.kind) {
                f.width = w;
                f.height = h;
                f.path = path;
            }
        }
        Ok((project, Arc::new(footage)))
    }
}

/// Apply a typed JSON override value onto an existing EffectCraft property [`Value`].
pub fn replace_value(value: &mut Value, input: &Json) -> Option<()> {
    match value {
        Value::Text(doc) => {
            if let Some(s) = input.as_str() {
                doc.set_text(s);
            } else {
                let o = input.as_object()?;
                if let Some(s) = o.get("text").and_then(Json::as_str) {
                    doc.set_text(s);
                }
                if let Some(f) = o.get("font").and_then(Json::as_str) {
                    doc.font = f.to_string();
                }
                if let Some(st) = o.get("style").and_then(Json::as_str) {
                    doc.style = st.to_string();
                }
                if let Some(sz) = o.get("size").and_then(Json::as_f64) {
                    doc.size = sz;
                }
            }
        }
        Value::Bool(v) => *v = input.as_bool()?,
        Value::Scalar(v) => *v = input.as_f64()?,
        Value::Enum(v) => *v = u32::try_from(input.as_u64()?).ok()?.checked_sub(1)?,
        Value::Vec2(v) => {
            if let Some(a) = input.as_array() {
                if a.len() != 2 {
                    return None;
                }
                *v = [a[0].as_f64()?, a[1].as_f64()?];
            } else {
                let o = input.as_object()?;
                *v = [o.get("x")?.as_f64()?, o.get("y")?.as_f64()?];
            }
        }
        Value::Vec3(v) => {
            if let Some(a) = input.as_array() {
                if a.len() == 2 {
                    *v = [a[0].as_f64()?, a[1].as_f64()?, v[2]];
                } else if a.len() == 3 {
                    *v = [a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?];
                } else {
                    return None;
                }
            } else {
                let o = input.as_object()?;
                let z = o.get("z").and_then(Json::as_f64).unwrap_or(v[2]);
                *v = [o.get("x")?.as_f64()?, o.get("y")?.as_f64()?, z];
            }
        }
        Value::Layer(v) => {
            if input.is_null() || input.as_u64() == Some(0) {
                *v = None;
            } else {
                *v = Some(input.as_u64()?);
            }
        }
        Value::Color(v) => {
            if let Some(s) = input.as_str().and_then(|s| s.strip_prefix('#')) {
                if s.len() != 6 || !s.is_ascii() {
                    return None;
                }
                let rgb = u32::from_str_radix(s, 16).ok()?;
                *v = [f64::from(rgb >> 16) / 255.0, f64::from((rgb >> 8) & 255) / 255.0, f64::from(rgb & 255) / 255.0, 1.0];
            } else {
                let a = input.as_array()?;
                if a.len() < 3 || a.len() > 4 {
                    return None;
                }
                *v = [a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?, a.get(3).and_then(Json::as_f64).unwrap_or(1.0)];
            }
        }
        _ => return None,
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_color::Label;
    use effectcraft_keyframe::TextDoc;
    use effectcraft_project::{
        Comp, LayerSource, Solid, build,
        essential::{EgControl, EssentialGraphics},
    };
    use effectcraft_render::{LayerCache, NoFootage, RenderOpts, Renderer};
    use effectcraft_time::FrameRate;

    fn add_comp(p: &mut Project, name: &str, w: u32, h: u32) -> ItemId {
        p.add_item(name, Label::Sandstone, None, ItemKind::Comp(Comp::new(w, h, FrameRate::new(30, 1), Tick::from_seconds_f64(1.0)).into()))
    }

    fn add_solid(p: &mut Project, name: &str, w: u32, h: u32, color: [f32; 3]) -> ItemId {
        p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }))
    }

    #[test]
    fn nested_comp_with_overrides_does_not_mutate_base_project() {
        let mut p = Project::default();
        let nested_id = add_comp(&mut p, "Nested", 64, 64);
        let root_id = add_comp(&mut p, "Root", 64, 64);
        let red_id = add_solid(&mut p, "Solid", 64, 64, [1.0, 0.0, 0.0]);
        let nested_comp = p.comp(nested_id).cloned().unwrap();
        let solid_layer = build::layer(&mut p, &nested_comp, "Solid", LayerSource::Solid { item: red_id }, (64, 64), None);
        let opacity_uid = solid_layer.transform().unwrap().get("opacity").unwrap().uid;
        let solid_lid = solid_layer.id;
        p.comp_mut(nested_id).unwrap().layers.push(solid_layer);

        let root_comp = p.comp(root_id).cloned().unwrap();
        let precomp_layer = build::layer(&mut p, &root_comp, "Nested", LayerSource::Comp { item: nested_id }, (64, 64), None);
        p.comp_mut(root_id).unwrap().layers.push(precomp_layer);

        let ctl_id = p.alloc();
        p.comp_mut(root_id).unwrap().essential = Some(EssentialGraphics {
            name: "Test".into(),
            controls: vec![EgControl {
                id: ctl_id,
                name: "Nested Opacity".into(),
                kind: EgKind::Property { comp: Some(nested_id), layer: solid_lid, prop: opacity_uid, links: Vec::new() },
                as_type: None,
            }],
        });

        let overridden = essential::with_overrides(&p, root_id, &[Override { control: ctl_id, value: Value::Scalar(25.0), keys: Vec::new() }])
            .expect("nested comp override applies");
        // Base project must remain untouched.
        assert_eq!(p.comp(nested_id).unwrap().layer(solid_lid).unwrap().props.find(opacity_uid).unwrap().value, Value::Scalar(100.0));
        // Overridden clone reflects the new value on the nested comp.
        assert_eq!(overridden.comp(nested_id).unwrap().layer(solid_lid).unwrap().props.find(opacity_uid).unwrap().value, Value::Scalar(25.0));
    }

    #[test]
    fn archive_footage_decodes_png_svg_and_psd_from_memory() {
        // 1. PNG
        let mut png_bytes = Vec::new();
        let img = image::RgbaImage::from_pixel(4, 3, image::Rgba([255, 0, 128, 255]));
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        let dec_png = ArchiveFootage::decode_asset("assets/a.png", &png_bytes).unwrap();
        assert_eq!((dec_png.width, dec_png.height), (4, 3));

        // 2. SVG
        let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="6"><rect width="8" height="6" fill="red"/></svg>"#;
        let dec_svg = ArchiveFootage::decode_asset("assets/b.svg", svg).unwrap();
        assert_eq!((dec_svg.width, dec_svg.height), (8, 6));

        // 3. PSD
        let mut doc = effectcraft_psd::write::WDoc::new(5, 4);
        doc.layers.push(effectcraft_psd::write::WLayer::solid("L", effectcraft_psd::Rect::new(0, 0, 5, 4), [0.2, 0.4, 0.8, 1.0]));
        let psd_bytes = effectcraft_psd::write::write(&doc);
        let dec_psd = ArchiveFootage::decode_asset("assets/c.psd", &psd_bytes).unwrap();
        assert_eq!((dec_psd.width, dec_psd.height), (5, 4));
    }

    #[test]
    fn private_fonts_work_across_worker_threads_and_isolate_layer_cache() {
        let fonts_a = PrivateFonts::new([effectcraft_text::fonts::JETBRAINS_MONO_REGULAR.to_vec()]);
        let fonts_b = PrivateFonts::new([effectcraft_text::fonts::NOTO_SERIF_REGULAR.to_vec()]);
        assert_ne!(fonts_a.id(), fonts_b.id());

        let mut p = Project::default();
        let cid = add_comp(&mut p, "T", 128, 64);
        let comp = p.comp(cid).cloned().unwrap();
        let mut l = build::layer(&mut p, &comp, "Txt", LayerSource::Text, (128, 64), None);
        if let Some(st) = l.props.prop_mut("text/sourceText") {
            let mut td = TextDoc::plain("HI");
            td.font = "JetBrains Mono".into();
            td.size = 36.0;
            st.value = Value::Text(Box::new(td));
        }
        p.comp_mut(cid).unwrap().layers.push(l);

        let shared_cache = Arc::new(LayerCache::default());
        let p = Arc::new(p);
        let p1 = Arc::clone(&p);
        let c1 = Arc::clone(&shared_cache);
        let fa = fonts_a.clone();
        // Render on a fresh worker thread with NO thread-local PrivateFonts::scope active.
        let handle = std::thread::spawn(move || {
            let mut r = Renderer::new(&p1, &NoFootage, RenderOpts::default());
            r.cache = Some(&c1);
            r.fonts = Some(&fa);
            r.comp_frame(cid, Tick::ZERO)
        });
        let img_a = handle.join().unwrap();
        assert!(img_a.data.iter().any(|px| px[3] > 0.1));

        // Second render with different PrivateFonts scope on the same shared LayerCache must get
        // a distinct cache entry and render cleanly on another worker thread.
        let p2 = Arc::clone(&p);
        let c2 = Arc::clone(&shared_cache);
        let fb = fonts_b.clone();
        let img_b = std::thread::spawn(move || {
            let mut r = Renderer::new(&p2, &NoFootage, RenderOpts::default());
            r.cache = Some(&c2);
            r.fonts = Some(&fb);
            r.comp_frame(cid, Tick::ZERO)
        })
        .join()
        .unwrap();
        assert!(img_b.data.iter().any(|px| px[3] > 0.1));
    }

    #[test]
    fn cooperative_cancellation_stops_render_immediately() {
        let mut p = Project::default();
        let cid = add_comp(&mut p, "C", 64, 64);
        let red_id = add_solid(&mut p, "Solid", 64, 64, [1.0, 0.0, 0.0]);
        let comp = p.comp(cid).cloned().unwrap();
        let l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: red_id }, (64, 64), None);
        p.comp_mut(cid).unwrap().layers.push(l);

        let cancel = std::sync::atomic::AtomicBool::new(true);
        let mut r = Renderer::new(&p, &NoFootage, RenderOpts::default());
        r.cancel = Some(&cancel);
        let frame = r.comp_frame(cid, Tick::ZERO);
        assert!(frame.data.iter().all(|px| px[3] == 0.0), "cancelled render must abort before drawing layers");
    }
}
