use crate::config::{Config, Preset};

pub fn install_builtin_presets(config: &mut Config) {
    let builtins = [
        ("Qwen-Agent", "--jinja --temp 0.7"),
        ("Coder", "--temp 0.2"),
        ("Vision", "--temp 0.7"),
        ("Embeddings", "--embedding"),
    ];
    for (name, args) in builtins {
        if !config.presets.iter().any(|p| p.name == name) {
            config.presets.push(Preset { name: name.into(), args: args.into() });
        }
    }
}
