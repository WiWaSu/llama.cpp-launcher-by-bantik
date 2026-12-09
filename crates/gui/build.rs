use std::{env, path::PathBuf, process::Command};

fn main() {
    let config = slint_build::CompilerConfiguration::new()
        .with_style("fluent-dark".into())
        .with_default_translation_context(slint_build::DefaultTranslationContext::None)
        .with_bundled_translations("lang");
    slint_build::compile_with_config("ui/app.slint", config).expect("slint");
    println!("cargo:rerun-if-changed=app.rc");
    println!("cargo:rerun-if-changed=assets/app.ico");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        let tmp = env::temp_dir().join(format!("llm-gui-{}.o", std::process::id()));
        let ok = Command::new("windres")
            .current_dir(env::var("CARGO_MANIFEST_DIR").unwrap())
            .args(["-O", "coff", "app.rc", "-o"])
            .arg(&tmp)
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            let obj = PathBuf::from(env::var("OUT_DIR").unwrap()).join("app-res.o");
            std::fs::copy(&tmp, &obj).unwrap();
            let _ = std::fs::remove_file(&tmp);
            println!("cargo:rustc-link-arg-bins={}", obj.display());
        } else {
            println!("cargo:warning=windres не найден, exe будет без значка");
        }
    } else {
        embed_resource::compile("app.rc", embed_resource::NONE).manifest_optional().unwrap();
    }
}
