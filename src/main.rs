//! agent-CLI: an agent in the terminal, for a model of this machine or of an API. The whole session is in main, step by
//! step, and each step is a function it calls.

use std::env;
use std::sync::Arc;

use agent_cli::agent::conversation::Conversation;
use agent_cli::agent::prompt::read_system_prompt;
use agent_cli::arguments::read_arguments;
use agent_cli::commands::{is_command, load_model, run_command};
use agent_cli::config::{Settings, load_settings};
use agent_cli::history::queries::History;
use agent_cli::inference::api::{open_api_model, openrouter};
use agent_cli::inference::catalog::{Catalog, OpenModel};
use agent_cli::inference::generation::open_local_model;
use agent_cli::paths::home_folder;
use agent_cli::rag::embeddings::EmbeddingModel;
use agent_cli::rag::recall::Recall;
use agent_cli::resume::resume_conversation;
use agent_cli::screen::background::{Happening, Screen};
use agent_cli::tools::toolbox::Toolbox;
use agent_cli::turn::{generate_reply, recall_earlier_turns, run_tools};
use agent_cli::{AppResult, Failure};

/// Run the session: open the screen, load the model and answer each message of the user until they quit.
fn main() -> Result<(), Failure> {
    let arguments = read_arguments();
    let settings = load_settings()?;
    let toolbox = open_toolbox()?;
    let mut conversation = start_conversation(&settings)?;
    let catalog = Arc::new(Catalog::new(models_configured(&settings)));
    let screen = Screen::open(&catalog)?;
    if arguments.resumes {
        resume_conversation(&mut conversation, &toolbox, &screen)?;
    }
    load_first_model(&catalog, &screen)?;

    while let Some(message) = screen.wait_for_message() {
        if is_command(&message) {
            run_command(&message, &catalog, &screen)?;
            continue;
        }
        let model = catalog.model_in_use()?;
        conversation.cut_oldest_turns_if_full(model.context_limit());
        conversation.add_message(message);
        recall_earlier_turns(&mut conversation, &screen);
        while let Some(reply) = generate_reply(&model, &mut conversation, &toolbox, &screen) {
            conversation.add_reply(&reply);
            if !reply.asks_for_tools() {
                break;
            }
            let results = run_tools(&reply.tool_calls, &toolbox, &screen);
            conversation.add_results(results);
        }
        let end = conversation.save_turn();
        screen.show(Happening::TurnEnded { end, tokens_in_context: conversation.tokens_in_context });
    }

    screen.close()?;
    catalog.close();
    Ok(())
}

/// Return the tools, which act from the folder the user called agentcli in, as a command typed there would.
fn open_toolbox() -> AppResult<Toolbox> {
    Toolbox::new(&env::current_dir()?)
}

/// Return a new conversation with the system prompt configured, saved in the history of the current folder.
fn start_conversation(settings: &Settings) -> AppResult<Conversation> {
    let system_prompt = read_system_prompt(settings.system_prompt_path.as_deref())?;
    let history_file = home_folder()?.join(".agent-cli").join("history.db");
    let history = Arc::new(History::new(&history_file, &env::current_dir()?)?);
    let recall = recall_configured(settings, &history);
    Ok(Conversation::new(system_prompt, history, recall))
}

/// Return the search of earlier turns when an embedding model is configured, otherwise None.
fn recall_configured(settings: &Settings, history: &Arc<History>) -> Option<Recall> {
    let name = settings.embedding_model.as_ref()?;
    let client = Arc::new(openrouter(settings.api_key.as_ref()?));
    Some(Recall::new(EmbeddingModel::new(client, name), history.clone()))
}

/// Return the name of each model configured, with what opens it: the local one first.
fn models_configured(settings: &Settings) -> Vec<(String, OpenModel)> {
    let mut how_to_open: Vec<(String, OpenModel)> = Vec::new();
    if let Some(model_path) = settings.model_path.clone() {
        let local_name = model_path.file_stem().unwrap_or_default().display().to_string();
        let rpc_servers = settings.rpc_servers.clone();
        let open_model: OpenModel = Box::new(move || Ok(Arc::new(open_local_model(&model_path, &rpc_servers)?)));
        how_to_open.push((local_name, open_model));
    }
    let Some(api_key) = &settings.api_key else {
        return how_to_open;
    };
    let client = Arc::new(openrouter(api_key));
    for name in settings.api_models.clone() {
        let client = client.clone();
        let name_there = name.clone();
        let open_model: OpenModel = Box::new(move || Ok(Arc::new(open_api_model(client.clone(), &name_there)?)));
        how_to_open.push((name, open_model));
    }
    how_to_open
}

/// Load the first model configured, the local one when there is one. Without a model there is no session.
fn load_first_model(catalog: &Catalog, screen: &Screen) -> AppResult<()> {
    // There is always a first one: settings with no model are refused when they are loaded.
    let first_name = &catalog.names()[0];
    load_model(first_name, catalog, screen).map_err(|error| format!("could not load the model: {error}").into())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// Return settings with a local model, those API models and that embedding model.
    fn settings(api_key: Option<&str>, api_models: &[&str], embedding_model: Option<&str>) -> Settings {
        Settings {
            model_path: Some(PathBuf::from("folder/local-model.gguf")),
            rpc_servers: Vec::new(),
            api_key: api_key.map(str::to_string),
            api_models: api_models.iter().map(|name| name.to_string()).collect(),
            system_prompt_path: None,
            embedding_model: embedding_model.map(str::to_string),
        }
    }

    /// The session starts on the first name: the local model when there is one, then the API models as written.
    #[test]
    fn local_model_comes_first() {
        let names = |settings: Settings| Catalog::new(models_configured(&settings)).names();
        let settings_with_both = settings(Some("a-key"), &["author/two", "author/one"], None);
        assert_eq!(names(settings_with_both), ["local-model", "author/two", "author/one"]);
        assert_eq!(names(settings(None, &[], None)), ["local-model"]);
        let mut only_api_models = settings(Some("a-key"), &["author/one"], None);
        only_api_models.model_path = None;
        assert_eq!(names(only_api_models), ["author/one"]);
    }

    /// The key alone does not turn the search on, so the turns of a local model never leave the machine.
    #[test]
    fn earlier_turns_are_searched_only_with_an_embedding_model() {
        let folder = tempfile::tempdir().unwrap();
        let history = Arc::new(History::new(&folder.path().join("history.db"), folder.path()).unwrap());
        assert!(recall_configured(&settings(Some("a-key"), &["author/one"], None), &history).is_none());
        assert!(recall_configured(&settings(Some("a-key"), &[], Some("author/embedding")), &history).is_some());
    }
}
