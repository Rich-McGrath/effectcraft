//! Headless AE `.mogrt` CLI adapter backed by [`effectcraft_engine::ae_template::AeTemplate`].
//! Overrides use the source control UUID only; private fonts travel on [`Session::fonts`].

use crate::Failure;
use effectcraft_engine::{Session, ae_template::AeTemplate};
use serde_json::{Map, Value as Json};

pub(super) fn accepts(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".mogrt")
}

fn error(e: impl ToString) -> Failure {
    Failure::Error(e.to_string())
}

pub(super) fn prepare(session: &mut Session, path: &str, values: &Map<String, Json>) -> Result<(), Failure> {
    let template = AeTemplate::from_file(path).map_err(error)?;
    for loss in &template.report().losses {
        eprintln!("AE import {:?}: {}", loss.category, loss.count);
    }
    for name in &template.report().missing_fonts {
        eprintln!("Missing font: {name}");
    }
    if !template.bindings().unresolved.is_empty() {
        eprintln!("Unresolved controls: {}", template.bindings().unresolved.len());
    }
    let (project, footage) = template.with_overrides(values).map_err(error)?;
    let owner = template.owner_comp();
    session.replace_project(project, None);
    session.footage = footage;
    session.fonts = Some(template.fonts().clone());
    session.execute("comp.open", serde_json::json!({"comp": owner.0})).map_err(error)?;
    Ok(())
}

#[test]
fn overrides_are_typed() {
    use effectcraft_engine::{ae_template::replace_value, project::Value};
    let mut color = Value::Color([0.; 4]);
    assert!(replace_value(&mut color, &Json::from("#0080ff")).is_some());
    assert_eq!(color, Value::Color([0., 128. / 255., 1., 1.]));
    assert!(replace_value(&mut color, &Json::from(1)).is_none());
}
