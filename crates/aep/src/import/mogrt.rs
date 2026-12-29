//! Bind the AE property paths in an inspected package without reading UI labels.
use super::SourceIds;
use craft_mogrt::{AeBinding, AeMogrtPackage, Role};
use effectcraft_project::{
    GroupKind, ItemId, Layer, Project,
    essential::{EgControl, EgKind, EgLink, EssentialGraphics},
};
use std::collections::HashMap;

#[derive(Default, Debug)]
pub struct PanelBindings {
    /// Definition UUID to panel composition and control ID.
    pub controls: HashMap<String, (ItemId, u64)>,
    pub unresolved: Vec<String>,
}

fn property(layer: &Layer, path: &[(String, u32)]) -> Option<u64> {
    match path {
        [(a, _), (b, _)] if a == "ADBE Text Properties" && b == "ADBE Text Document" => Some(layer.props.prop("text/sourceText")?.uid),
        [(a, _), (b, _)] if a == "ADBE Transform Group" => {
            let id = match b.as_str() {
                "ADBE Anchor Point" => "anchor",
                "ADBE Position" => "position",
                "ADBE Opacity" => "opacity",
                "ADBE Scale" => "scale",
                "ADBE Orientation" => "orientation",
                "ADBE Rotate X" => "rotationX",
                "ADBE Rotate Y" => "rotationY",
                "ADBE Rotate Z" => "rotation",
                "ADBE Position_0" => "positionX",
                "ADBE Position_1" => "positionY",
                "ADBE Position_2" => "positionZ",
                _ => return None,
            };
            Some(layer.transform()?.get(id)?.uid)
        }
        [(a, _), (name, slot), (parameter, n)] if a == "ADBE Effect Parade" => {
            let map = crate::effect_map::by_match_name(name)?;
            if parameter != &format!("{name}-{n:04}") {
                return None;
            }
            let param = map.params.iter().find(|p| p.index == *n as usize)?;
            let effects = layer.effects()?;
            let is_match = |g: &&effectcraft_project::PropGroup| matches!(&g.kind, GroupKind::Effect { effect } if effect == map.effect);
            let fx = effects.groups().nth(*slot as usize).filter(is_match).or_else(|| {
                let mut matches = effects.groups().filter(is_match);
                let first = matches.next()?;
                matches.next().is_none().then_some(first)
            })?;
            Some(fx.prop(param.target)?.uid)
        }
        _ => None,
    }
}

fn target(project: &Project, ids: &SourceIds, owner: ItemId, b: &AeBinding) -> Option<EgKind> {
    let comp = *ids.comps.get(&b.target_comp)?;
    let layer = *ids.layers.get(&(b.target_comp, b.target_layer))?;
    let l = project.comp(comp)?.layer(layer)?;
    let nested = (comp != owner).then_some(comp);
    if matches!(b.path.as_slice(),[(a,_),(b,_)] if a=="ADBE Source Options Group" && b=="ADBE Layer Source Alternate") {
        return Some(EgKind::Media { comp: nested, layer });
    }
    Some(EgKind::Property { comp: nested, layer, prop: property(l, &b.path)?, links: Vec::new() })
}

/// Attach controls to their declaring panel. A target can live in a nested composition.
/// Unmapped paths are returned explicitly and never guessed from a name.
pub fn bind(project: &mut Project, ids: &SourceIds, package: &AeMogrtPackage) -> PanelBindings {
    let template = &package.report.template;
    let mut result = PanelBindings::default();
    let mut panels: HashMap<ItemId, EssentialGraphics> = HashMap::new();
    for item in &template.items {
        if item.hidden || !matches!(item.role, Role::Editable { .. }) {
            continue;
        }
        let mut paths = package.bindings.iter().filter(|b| b.control_id == item.id && i64::from(b.client_type) == item.client_type);
        let mut resolve = || {
            let first = paths.next()?;
            let owner = *ids.comps.get(&first.panel_comp)?;
            let mut kind = target(project, ids, owner, first)?;
            for b in paths.by_ref() {
                if b.panel_comp != first.panel_comp {
                    return None;
                }
                let EgKind::Property { comp, layer, prop, .. } = target(project, ids, owner, b)? else { return None };
                let EgKind::Property { links, .. } = &mut kind else { return None };
                links.push(EgLink { comp, layer, prop });
            }
            Some((owner, kind))
        };
        let Some((owner, kind)) = resolve() else {
            result.unresolved.push(item.id.clone());
            continue;
        };
        let id = project.alloc();
        panels.entry(owner).or_insert_with(|| EssentialGraphics { name: template.name.clone(), controls: Vec::new() }).controls.push(EgControl {
            id,
            name: item.label.clone(),
            kind,
            as_type: None,
        });
        result.controls.insert(item.id.clone(), (owner, id));
    }
    for (owner, panel) in panels {
        if let Some(comp) = project.comp_mut(owner) {
            comp.essential = Some(panel)
        }
    }
    result
}

#[test]
fn transform_targets_use_match_names() {
    use effectcraft_project::{Comp, LayerSource, build};
    use effectcraft_time::{FrameRate, Tick};
    let mut project = Project::default();
    let comp = Comp::new(200, 100, FrameRate::new(24, 1), Tick::ZERO);
    let l = build::layer(&mut project, &comp, "arbitrary", LayerSource::Null, (10, 10), None);
    let path = [("ADBE Transform Group".to_string(), u32::MAX), ("ADBE Position".to_string(), u32::MAX)];
    assert_eq!(property(&l, &path), l.props.prop("transform/position").map(|p| p.uid));
    assert!(property(&l, &path).is_some());
    assert!(property(&l, &path[..1]).is_none());
}
