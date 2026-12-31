//! The commands of a session: what the user types starting with a slash, and what each one does.

use crate::AppResult;
use crate::inference::catalog::Catalog;
use crate::screen::background::{Happening, Screen};
use crate::screen::messages::Tone;

/// Tell whether what the user typed is a command: it starts with a slash that has no space after it.
pub fn is_command(text: &str) -> bool {
    text.starts_with('/') && !text.starts_with("/ ")
}

/// Run the command the user typed, and show on the screen what it did or why it could not.
pub fn run_command(text: &str, catalog: &Catalog, screen: &Screen) -> AppResult<()> {
    let typed = text.trim_start_matches('/');
    let (name, argument) = typed.split_once(' ').unwrap_or((typed, ""));
    match name {
        "model" => choose_model(argument.trim(), catalog, screen),
        "think" => choose_thinking(argument.trim(), catalog, screen)?,
        _ => screen.notice(&format!("no such command: /{name}   commands: /model, /think"), Tone::Warning),
    }
    Ok(())
}

/// Return every command the user can type now: each one alone, then with each choice it takes.
pub fn completions(catalog: &Catalog) -> Vec<String> {
    let mut lines = vec!["/model".to_string(), "/think".to_string()];
    let names = catalog.names();
    for number in 1..=names.len() {
        lines.push(format!("/model {number}"));
    }
    for name in names {
        lines.push(format!("/model {name}"));
    }
    if let Ok(model) = catalog.model_in_use() {
        for option in model.thinking_options() {
            lines.push(format!("/think {option}"));
        }
    }
    lines
}

/// Load the model chosen, or list the models when none is given. The one in use is loaded again.
fn choose_model(choice: &str, catalog: &Catalog, screen: &Screen) {
    if choice.is_empty() {
        return screen.notice(&list_of_models(catalog), Tone::Muted);
    }
    let Some(name) = name_chosen(choice, catalog.names()) else {
        return screen.notice(&format!("no such model: {choice}\n{}", list_of_models(catalog)), Tone::Warning);
    };
    screen.notice(&format!("opening {name}…"), Tone::Muted);
    if let Err(error) = load_model(&name, catalog, screen) {
        screen.notice(&format!("could not open {name}: {error}"), Tone::Error);
    }
}

/// Load the model of that name and put it in use, showing on the screen that it loads and that it is ready.
pub fn load_model(name: &str, catalog: &Catalog, screen: &Screen) -> AppResult<()> {
    screen.show(Happening::LoadingModel);
    catalog.open(name)?;
    let context_tokens = catalog.model_in_use()?.context_limit();
    screen.show(Happening::ModelLoaded { name: name.to_string(), context_tokens });
    Ok(())
}

/// Return the models available, one numbered line each, with the one in use marked.
fn list_of_models(catalog: &Catalog) -> String {
    let mut lines = vec!["models   /model <number or name> switches".to_string()];
    for (index, name) in catalog.names().iter().enumerate() {
        let mark = if catalog.name_in_use().as_ref() == Some(name) { "  (in use)" } else { "" };
        lines.push(format!("  {}  {name}{mark}", index + 1));
    }
    lines.join("\n")
}

/// Return the name of the model chosen by its number in the list or by its name, or None when there is none.
fn name_chosen(choice: &str, names: Vec<String>) -> Option<String> {
    for (index, name) in names.into_iter().enumerate() {
        if choice == name || choice.parse() == Ok(index + 1) {
            return Some(name);
        }
    }
    None
}

/// Choose how much the model in use thinks, or tell the choice in use and the others when none is given.
fn choose_thinking(option: &str, catalog: &Catalog, screen: &Screen) -> AppResult<()> {
    let model = catalog.model_in_use()?;
    let options = model.thinking_options().join(", ");
    if option.is_empty() {
        screen.notice(&format!("thinking: {}   options: {options}", model.thinking()), Tone::Muted);
    } else if model.thinking_options().contains(&option) {
        catalog.set_thinking(option)?;
        screen.notice(&format!("thinking: {option}"), Tone::Muted);
    } else {
        screen.notice(&format!("no such thinking option: {option}   options: {options}"), Tone::Warning);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::inference::catalog::OpenModel;
    use crate::testing::{ScriptedModel, told_to};

    /// Return a catalog of a model in use, another one, and one that does not open.
    fn catalog() -> Catalog {
        let new: fn() -> OpenModel = || Box::new(|| Ok(Arc::new(ScriptedModel::saying(&[]))));
        let broken: OpenModel = Box::new(|| Err("the server did not answer".into()));
        let catalog =
            Catalog::new(vec![("local".into(), new()), ("author/model".into(), new()), ("broken".into(), broken)]);
        catalog.open("local").unwrap();
        catalog
    }

    /// Run the command and return what it told the screen, in words.
    fn told_by(typed: &str, catalog: &Catalog) -> Vec<String> {
        let (screen, happenings, _messages) = Screen::for_a_test();
        run_command(typed, catalog, &screen).unwrap();
        told_to(&happenings)
    }

    /// A slash followed by a space, or anywhere but the start, is text for the model.
    #[test]
    fn only_a_slash_at_the_start_makes_a_command() {
        assert!(is_command("/think") && is_command("/") && is_command("/etc/hosts"));
        assert!(!is_command("/ think") && !is_command("a /think") && !is_command(""));
    }

    /// Each command says what it did, or why it could not.
    #[test]
    fn commands_say_what_they_did() {
        let list = "models   /model <number or name> switches\n  1  local  (in use)\n  2  author/model\n  3  broken";
        for (typed, told) in [
            ("/model", format!("Muted: {list}")),
            ("/model 4", format!("Warning: no such model: 4\n{list}")),
            ("/model other", format!("Warning: no such model: other\n{list}")),
            ("/think", "Muted: thinking: on   options: on, off".to_string()),
            ("/think max", "Warning: no such thinking option: max   options: on, off".to_string()),
            ("/quit now", "Warning: no such command: /quit   commands: /model, /think".to_string()),
        ] {
            assert_eq!(told_by(typed, &catalog()), [told], "{typed}");
        }
    }

    /// The model is chosen by number or by name, and the one in use can be chosen too, which loads it again.
    #[test]
    fn model_chosen_is_loaded() {
        for (typed, name) in
            [("/model 2", "author/model"), ("/model  author/model ", "author/model"), ("/model 1", "local")]
        {
            let catalog = catalog();
            let expected = [
                format!("Muted: opening {name}…"),
                "loading a model".to_string(),
                format!("loaded {name} with 1000000 tokens"),
            ];
            assert_eq!(told_by(typed, &catalog), expected);
            assert_eq!(catalog.name_in_use().as_deref(), Some(name));
        }
    }

    /// A model that does not open says why, and the one in use stays.
    #[test]
    fn model_that_does_not_open_says_why() {
        let catalog = catalog();
        let told = told_by("/model broken", &catalog);
        assert_eq!(told.last().unwrap(), "Error: could not open broken: the server did not answer");
        assert_eq!(catalog.name_in_use().as_deref(), Some("local"));
    }

    /// The thinking chosen goes to the model in use.
    #[test]
    fn thinking_chosen_goes_to_the_model() {
        let catalog = catalog();
        assert_eq!(told_by("/think off", &catalog), ["Muted: thinking: off"]);
        assert_eq!(catalog.model_in_use().unwrap().thinking(), "off");
    }

    /// The message box suggests the commands, the models by number and name, and the options of the model in use.
    #[test]
    fn completions_are_the_commands_with_every_choice() {
        let mut expected = vec!["/model", "/think", "/model 1", "/model 2", "/model 3"];
        expected.extend(["/model local", "/model author/model", "/model broken", "/think on", "/think off"]);
        assert_eq!(completions(&catalog()), expected);
    }
}
