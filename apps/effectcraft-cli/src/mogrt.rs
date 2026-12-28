//! Headless AE template rendering. Overrides use the source UUID only.
use crate::Failure;
use craft_mogrt::AeMogrtPackage;
use effectcraft_engine::{
    Session,
    project::{ItemKind, Project, Value, essential::EgKind},
};
use effectcraft_text::fonts;
use serde_json::{Map, Value as Json};
use std::{io::Read, sync::Arc};

pub(super) fn accepts(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".mogrt")
}

thread_local! {
    static PACKAGE:std::cell::RefCell<Option<AeMogrtPackage>>=const{std::cell::RefCell::new(None)};
}
fn error(e: impl ToString) -> Failure {
    Failure::Error(e.to_string())
}

pub(super) fn with_package(path: &str, run: impl FnOnce() -> Result<(), Failure>) -> Result<(), Failure> {
    let options = craft_mogrt::Options::default();
    let mut data = Vec::new();
    std::fs::File::open(path).map_err(error)?.take(options.limits.input_bytes + 1).read_to_end(&mut data).map_err(error)?;
    let package = AeMogrtPackage::read(data.into(), &options).map_err(error)?;
    let fonts = fonts::PrivateFonts::new(package.report.template.embedded_fonts.iter().map(|f| f.bytes.to_vec()));
    PACKAGE.set(Some(package));
    let result = fonts.scope(run);
    PACKAGE.set(None);
    result
}

fn replace(value: &mut Value, input: &Json) -> Option<()> {
    match value {
        Value::Text(doc) => doc.set_text(input.as_str()?),
        Value::Bool(v) => *v = input.as_bool()?,
        Value::Scalar(v) => *v = input.as_f64()?,
        Value::Enum(v) => *v = u32::try_from(input.as_u64()?).ok()?.checked_sub(1)?,
        Value::Vec2(v) => {
            let a = input.as_array()?;
            if a.len() != 2 {
                return None;
            }
            *v = [a[0].as_f64()?, a[1].as_f64()?]
        }
        Value::Color(v) => {
            let s = input.as_str()?.strip_prefix('#')?;
            if s.len() != 6 || !s.is_ascii() {
                return None;
            }
            let rgb = u32::from_str_radix(s, 16).ok()?;
            *v = [f64::from(rgb >> 16) / 255., f64::from((rgb >> 8) & 255) / 255., f64::from(rgb & 255) / 255., 1.];
        }
        _ => return None,
    }
    Some(())
}

pub(super) fn prepare(session: &mut Session, values: &Map<String, Json>) -> Result<(), Failure> {
    use effectcraft_aep::import::{self, ImportOptions};
    let package = PACKAGE.take().ok_or_else(|| error("missing AE package"))?;
    let mut project = Project::default();
    let mut options = ImportOptions::new(&|_| false);
    options.allow_losses = true;
    options.has_font = &|name| !fonts::resolve(name, "").missing;
    let imported = import::import(&mut project, &package.project_bytes, &options).map_err(error)?;
    project.settings = imported.settings;
    let panel = import::mogrt::bind(&mut project, &imported.source_ids, &package);
    for loss in &imported.report.losses {
        eprintln!("AE import {:?}: {}", loss.category, loss.count);
    }
    for name in &imported.report.missing_fonts {
        eprintln!("Missing font: {name}");
    }
    if !panel.unresolved.is_empty() {
        eprintln!("Unresolved controls: {}", panel.unresolved.len());
    }
    let mut owners = panel.controls.values().map(|(id, _)| *id);
    let owner = owners.next().or_else(|| imported.comps.first().copied()).ok_or_else(|| error("missing composition"))?;
    if owners.any(|id| id != owner) {
        return Err(error("ambiguous AE panel"));
    }
    for (uuid, input) in values {
        let &(_, id) = panel.controls.get(uuid).ok_or_else(|| error(format!("unknown control {uuid}")))?;
        let control = project.comp(owner).and_then(|c| c.essential.as_ref()?.find(id)).ok_or_else(|| error("missing control"))?;
        let EgKind::Property { layer, prop, links } = control.kind.clone() else { return Err(error("unsupported control override")) };
        for (l, p) in std::iter::once((layer, prop)).chain(links.iter().map(|k| (k.layer, k.prop))) {
            let comp = project.comps().find(|(_, c)| c.layer(l).is_some()).map(|(i, _)| *i).ok_or_else(|| error("missing target composition"))?;
            let target = project.comp_mut(comp).and_then(|c| c.layer_mut(l)?.props.find_mut(p)).ok_or_else(|| error("missing target property"))?;
            if !target.keys.is_empty() {
                return Err(error("keyed override requires a time"));
            }
            replace(&mut target.value, input).ok_or_else(|| error(format!("invalid value for {uuid}")))?;
        }
    }
    let mut source = effectcraft_render::MemoryFootage::default();
    for id in imported.items {
        let Some(ItemKind::Footage(f)) = project.item(id).map(|i| &i.kind) else { continue };
        let path = f.path.replace('\\', "/");
        let mut assets = package.footage.iter().filter(|(name, _)| path == *name || path.ends_with(&format!("/{name}")));
        let (_, bytes) = assets.next().ok_or_else(|| error("external footage unavailable"))?;
        if assets.next().is_some() {
            return Err(error("ambiguous embedded footage"));
        }
        let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(error)?;
        let rgba = reader.decode().map_err(error)?.into_rgba8();
        source.insert(id, effectcraft_time::Tick::ZERO, Arc::new(effectcraft_raster::Image::from_rgba8(rgba.width(), rgba.height(), &rgba)));
    }
    session.replace_project(project, None);
    session.footage = Arc::new(source);
    session.execute("comp.open", serde_json::json!({"comp":owner.0})).map_err(error)?;
    Ok(())
}

#[test]
fn overrides_are_typed() {
    let mut color = Value::Color([0.; 4]);
    assert!(replace(&mut color, &Json::from("#0080ff")).is_some());
    assert_eq!(color, Value::Color([0., 128. / 255., 1., 1.]));
    assert!(replace(&mut color, &Json::from(1)).is_none());
}
