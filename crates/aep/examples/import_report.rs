//! Print importer coverage without rendering or opening media.
#![forbid(unsafe_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for file in std::env::args_os().skip(1) {
        let data = std::fs::read(file)?;
        #[cfg(feature = "mogrt")]
        if data.starts_with(b"PK") {
            let package = craft_mogrt::AeMogrtPackage::read(data.into(), &Default::default())?;
            let mut project = effectcraft_project::Project::default();
            let mut options = effectcraft_aep::import::ImportOptions::new(&|_| false);
            options.allow_losses = true;
            let imported = effectcraft_aep::import::import(&mut project, &package.project_bytes, &options)?;
            let bound = effectcraft_aep::import::mogrt::bind(&mut project, &imported.source_ids, &package);
            println!("{} controls, {} unresolved, {} placeholders", bound.controls.len(), bound.unresolved.len(), imported.report.imported.placeholder_effects);
            continue;
        }
        let report = effectcraft_aep::import::analyze(&data, &|path| std::path::Path::new(path).is_file())?;
        println!("{:?}", report.imported);
        for loss in report.losses {
            println!("{loss:?}");
        }
    }
    Ok(())
}
