//! Configuration: reads the AGENT_CLI_ variables. It is the only module that reads them.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::AppResult;
use crate::paths::with_home_expanded;

/// The variables read, each value by its name.
pub type Variables = HashMap<String, String>;

/// What the user configured. It has no Debug, so that the key is never printed by accident.
pub struct Settings {
    pub model_path: Option<PathBuf>,
    pub rpc_servers: Vec<String>,
    pub api_key: Option<String>,
    pub api_models: Vec<String>,
    pub system_prompt_path: Option<PathBuf>,
    pub embedding_model: Option<String>,
}

/// Return the folder of the project, where the .env is and where a relative path of the settings starts.
pub fn project_folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Return a value without the quotes around it or, when it has none, without the comment after it.
fn value_written(value: &str) -> &str {
    for quote in ['"', '\''] {
        if let Some(after_the_quote) = value.strip_prefix(quote)
            && let Some((quoted, _)) = after_the_quote.split_once(quote)
        {
            return quoted;
        }
    }
    match value.split_once(" #") {
        Some((before_the_comment, _)) => before_the_comment.trim_end(),
        None => value,
    }
}

/// Return the variables a .env file sets, one on each line; a comment or a line with no = sets none.
pub fn variables_in(text: &str) -> Variables {
    let mut variables = Variables::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim_start_matches("export ").trim();
        variables.insert(name.to_string(), value_written(value.trim()).to_string());
    }
    variables
}

/// Return the variables of the .env file, replaced by the environment where both set one; the file may be missing.
pub fn read_variables(env_file: &Path, environment: Variables) -> AppResult<Variables> {
    let text = match fs::read_to_string(env_file) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => String::new(),
        Err(error) => return Err(format!("{} cannot be read: {error}", env_file.display()).into()),
    };
    let mut variables = variables_in(&text);
    variables.extend(environment);
    Ok(variables)
}

/// Return the variables of the environment that are text, which leaves out none of the ones read here.
fn environment() -> Variables {
    let mut variables = Variables::new();
    for (name, value) in env::vars_os() {
        if let (Ok(name), Ok(value)) = (name.into_string(), value.into_string()) {
            variables.insert(name, value);
        }
    }
    variables
}

/// Return a variable without the spaces around it, or None when it is empty or missing.
fn text_or_none(variables: &Variables, name: &str) -> Option<String> {
    let value = variables.get(name)?.trim();
    if value.is_empty() {
        return None;
    }
    Some(value.to_string())
}

/// Return a variable as a path, or None when it is empty or missing.
fn path_or_none(variables: &Variables, name: &str) -> AppResult<Option<PathBuf>> {
    let Some(value) = text_or_none(variables, name) else {
        return Ok(None);
    };
    let path = with_home_expanded(&value).map_err(|error| format!("{name}: {error}"))?;
    Ok(Some(project_folder().join(path)))
}

/// Return the items of a variable that separates them by commas, without spaces and without empty items.
fn items_of(variables: &Variables, name: &str) -> Vec<String> {
    let mut items = Vec::new();
    if let Some(value) = variables.get(name) {
        for item in value.split(',') {
            if !item.trim().is_empty() {
                items.push(item.trim().to_string());
            }
        }
    }
    items
}

/// Build the settings from the variables, giving each value its type.
pub fn build_settings(variables: &Variables) -> AppResult<Settings> {
    Ok(Settings {
        model_path: path_or_none(variables, "AGENT_CLI_MODEL_PATH")?,
        rpc_servers: items_of(variables, "AGENT_CLI_RPC_SERVERS"),
        api_key: text_or_none(variables, "AGENT_CLI_API_KEY"),
        api_models: items_of(variables, "AGENT_CLI_API_MODELS"),
        system_prompt_path: path_or_none(variables, "AGENT_CLI_SYSTEM_PROMPT_PATH")?,
        embedding_model: text_or_none(variables, "AGENT_CLI_EMBEDDING_MODEL"),
    })
}

/// Read the .env file of the project folder and the environment, and return the settings, which have a model to open.
pub fn load_settings() -> AppResult<Settings> {
    let env_file = project_folder().join(".env");
    let settings = build_settings(&read_variables(&env_file, environment())?)?;
    check_models_configured(&settings)?;
    Ok(settings)
}

/// Return an error when the settings give the session no model it can open.
fn check_models_configured(settings: &Settings) -> AppResult<()> {
    if !settings.api_models.is_empty() && settings.api_key.is_none() {
        return Err("API models are configured without a key. Set AGENT_CLI_API_KEY in the .env file.".into());
    }
    if settings.embedding_model.is_some() && settings.api_key.is_none() {
        return Err("an embedding model is configured without a key. Set AGENT_CLI_API_KEY in .env.".into());
    }
    if settings.model_path.is_none() && settings.api_models.is_empty() {
        return Err("no model configured. Set AGENT_CLI_MODEL_PATH or AGENT_CLI_API_MODELS in .env.".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the settings that those variables give.
    fn settings_of(variables: &[(&str, &str)]) -> Settings {
        let mut all = Variables::new();
        for (name, value) in variables {
            all.insert(name.to_string(), value.to_string());
        }
        build_settings(&all).unwrap()
    }

    /// Return why the settings give the session no model, if they do.
    fn problem_of(variables: &[(&str, &str)]) -> Option<String> {
        check_models_configured(&settings_of(variables)).err().map(|error| error.to_string())
    }

    /// A variable that is missing or blank configures nothing.
    #[test]
    fn missing_or_blank_variables_configure_nothing() {
        let blank = [
            ("AGENT_CLI_MODEL_PATH", "   "),
            ("AGENT_CLI_API_KEY", " "),
            ("AGENT_CLI_API_MODELS", " , "),
            ("AGENT_CLI_EMBEDDING_MODEL", "  "),
        ];
        for settings in [settings_of(&[]), settings_of(&blank)] {
            assert_eq!(settings.model_path, None);
            assert_eq!(settings.api_key, None);
            assert_eq!(settings.system_prompt_path, None);
            assert_eq!(settings.embedding_model, None);
            assert!(settings.rpc_servers.is_empty() && settings.api_models.is_empty());
        }
    }

    /// A path loses the spaces around it, ~ is the home folder, and a relative one starts at the project folder.
    #[test]
    fn paths_start_at_the_home_or_at_the_project_folder() {
        let settings = settings_of(&[
            ("AGENT_CLI_MODEL_PATH", " ~/models/small.gguf "),
            ("AGENT_CLI_SYSTEM_PROMPT_PATH", "storage/prompt.md"),
        ]);
        assert_eq!(settings.model_path, Some(env::home_dir().unwrap().join("models/small.gguf")));
        assert_eq!(settings.system_prompt_path, Some(project_folder().join("storage/prompt.md")));
    }

    /// A list loses the spaces around each item and the empty items.
    #[test]
    fn lists_are_split_on_commas() {
        let settings = settings_of(&[("AGENT_CLI_RPC_SERVERS", "10.0.0.2:50052, 10.0.0.3:50052,")]);
        assert_eq!(settings.rpc_servers, ["10.0.0.2:50052", "10.0.0.3:50052"]);
    }

    /// A line of the file sets a variable, with or without quotes, spaces, export and a comment.
    #[test]
    fn env_file_is_read_line_by_line() {
        let variables = variables_in(
            "# a comment\nexport A=1\nB = \"x # y\" # note\nC='z'\nD=one, two\nE=\nF=a#b # note\r\nnot a variable\n",
        );
        let expected = [("A", "1"), ("B", "x # y"), ("C", "z"), ("D", "one, two"), ("E", ""), ("F", "a#b")];
        for (name, value) in expected {
            assert_eq!(variables[name], value, "{name}");
        }
        assert_eq!(variables.len(), expected.len());
    }

    /// When both set a variable the environment wins, even empty, and the rest of the file is kept.
    #[test]
    fn environment_replaces_the_env_file_which_may_be_missing() {
        let folder = tempfile::tempdir().unwrap();
        let env_file = folder.path().join(".env");
        let environment = Variables::from([("AGENT_CLI_RPC_SERVERS".to_string(), String::new())]);
        assert_eq!(read_variables(&env_file, environment.clone()).unwrap(), environment);
        fs::write(&env_file, "AGENT_CLI_RPC_SERVERS=10.0.0.9:1\nAGENT_CLI_API_MODELS=one,two\n").unwrap();
        let variables = read_variables(&env_file, environment).unwrap();
        assert_eq!(variables["AGENT_CLI_RPC_SERVERS"], "");
        assert_eq!(variables["AGENT_CLI_API_MODELS"], "one,two");
    }

    /// The .env is the one of the project folder, whatever folder the program is called from.
    #[test]
    fn project_folder_holds_the_env_example() {
        assert!(project_folder().join(".env.example").is_file());
        assert!(project_folder().join("Cargo.toml").is_file());
    }

    /// The error of a wrong value names its variable and carries no other one, such as the key.
    #[test]
    fn error_of_a_wrong_path_carries_no_other_variable() {
        let variables = Variables::from([
            ("AGENT_CLI_API_KEY".to_string(), "secret-value".to_string()),
            ("AGENT_CLI_MODEL_PATH".to_string(), "~someone/model.gguf".to_string()),
        ]);
        let error = build_settings(&variables).err().unwrap().to_string();
        assert!(error.contains("AGENT_CLI_MODEL_PATH") && !error.contains("secret-value"), "{error}");
    }

    /// The example file and the code name the same variables: none unread, none missing.
    #[test]
    fn every_variable_of_the_env_example_reaches_the_settings() {
        let example = fs::read_to_string(project_folder().join(".env.example")).unwrap();
        let mut variables = variables_in(&example);
        variables.values_mut().for_each(|value| *value = "12345".to_string());
        let settings = build_settings(&variables).unwrap();
        assert_eq!(variables.len(), 6);
        assert_eq!(settings.model_path, Some(project_folder().join("12345")));
        assert_eq!(settings.system_prompt_path, Some(project_folder().join("12345")));
        assert_eq!((settings.api_key.unwrap(), settings.embedding_model.unwrap()), ("12345".into(), "12345".into()));
        assert_eq!((settings.rpc_servers, settings.api_models), (vec!["12345".into()], vec!["12345".into()]));
    }

    /// A session needs a model it can open, and a key for whatever goes to OpenRouter.
    #[test]
    fn settings_that_open_no_model_are_refused() {
        let local = ("AGENT_CLI_MODEL_PATH", "model.gguf");
        let api = ("AGENT_CLI_API_MODELS", "author/model");
        let embedding = ("AGENT_CLI_EMBEDDING_MODEL", "author/embedding");
        let key = ("AGENT_CLI_API_KEY", "the-key");
        for (variables, problem) in [
            (vec![], "no model configured"),
            (vec![api], "API models are configured without a key"),
            (vec![local, api], "API models are configured without a key"),
            (vec![local, embedding], "an embedding model is configured without a key"),
        ] {
            assert!(problem_of(&variables).unwrap().starts_with(problem), "{variables:?}");
        }
        for variables in [vec![local], vec![key, api], vec![local, key, embedding]] {
            assert_eq!(problem_of(&variables), None, "{variables:?}");
        }
    }
}
