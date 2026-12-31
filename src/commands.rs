//! The commands of a session: what the user types starting with a slash, and what each one does.

use crate::AppResult;
use crate::inference::generation::LocalModel;
use crate::inference::model::Model;
use crate::screen::background::{Happening, Screen};
use crate::screen::messages::Tone;

/// Every line that is a command, in the order the message box suggests them.
pub const COMMANDS: [&str; 4] = ["/think", "/think on", "/think off", "/reload"];

/// Tell whether what the user typed is a command: it starts with a slash that has no space after it.
pub fn is_command(text: &str) -> bool {
    text.starts_with('/') && !text.starts_with("/ ")
}

/// Run the command the user typed, and show on the screen what it did or why it could not.
pub fn run_command(text: &str, model: &mut LocalModel, screen: &Screen) {
    let typed = text.trim_start_matches('/');
    let (name, argument) = typed.split_once(' ').unwrap_or((typed, ""));
    match name {
        "think" => choose_thinking(argument.trim(), model, screen),
        "reload" => {
            if let Err(error) = load_model(model, screen) {
                screen.notice(&format!("could not load {}: {error}", model.name()), Tone::Error);
            }
        }
        _ => screen.notice(&format!("no such command: /{name}   commands: /think, /reload"), Tone::Warning),
    }
}

/// Turn the thinking of the model on or off, or tell whether it is on when neither is given.
fn choose_thinking(choice: &str, model: &mut LocalModel, screen: &Screen) {
    match choice {
        "on" => model.thinking_is_on = true,
        "off" => model.thinking_is_on = false,
        "" => {}
        _ => return screen.notice(&format!("no such choice: {choice}   choices: on, off"), Tone::Warning),
    }
    let choice_in_use = if model.thinking_is_on { "on" } else { "off" };
    screen.notice(&format!("thinking: {choice_in_use}   choices: on, off"), Tone::Muted);
}

/// Load the model, or load it again, showing on the screen that it loads and that it is ready.
pub fn load_model(model: &mut LocalModel, screen: &Screen) -> AppResult<()> {
    screen.show(Happening::LoadingModel);
    model.load()?;
    screen.show(Happening::ModelLoaded { name: model.name(), context_tokens: model.context_limit() });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::testing::{small_model_file, told_to};

    /// Run the command on the model and return what it told the screen, in words.
    fn told_by(typed: &str, model: &mut LocalModel) -> Vec<String> {
        let (screen, happenings, _messages) = Screen::for_a_test();
        run_command(typed, model, &screen);
        told_to(&happenings)
    }

    /// A slash followed by a space, or anywhere but the start, is text for the model.
    #[test]
    fn only_a_slash_at_the_start_makes_a_command() {
        assert!(is_command("/think") && is_command("/") && is_command("/etc/hosts"));
        assert!(!is_command("/ think") && !is_command("a /think") && !is_command(""));
    }

    /// Each command says what it did, or why it could not, and the thinking chosen stays with the model.
    #[test]
    fn commands_say_what_they_did() {
        let mut model = LocalModel::new(Path::new("a-model.gguf"));
        for (typed, told, thinking_is_on) in [
            ("/think", "Muted: thinking: on   choices: on, off", true),
            ("/think off", "Muted: thinking: off   choices: on, off", false),
            ("/think max", "Warning: no such choice: max   choices: on, off", false),
            ("/think  on ", "Muted: thinking: on   choices: on, off", true),
            ("/model 2", "Warning: no such command: /model   commands: /think, /reload", true),
        ] {
            assert_eq!(told_by(typed, &mut model), [told], "{typed}");
            assert_eq!(model.thinking_is_on, thinking_is_on, "{typed}");
        }
    }

    /// A reload loads the same model again with the thinking it had, and one that fails says why.
    #[test]
    fn model_is_loaded_again_by_the_reload() {
        let mut model = LocalModel::new(&small_model_file());
        model.thinking_is_on = false;
        let told = told_by("/reload", &mut model);
        assert_eq!(told, ["loading a model", "loaded stories260K-f32 with 2048 tokens"]);
        assert!(!model.thinking_is_on);
        let told = told_by("/reload", &mut LocalModel::new(Path::new("a-model.gguf")));
        assert_eq!(told[1], "Error: could not load a-model: the model file a-model.gguf does not exist");
    }
}
