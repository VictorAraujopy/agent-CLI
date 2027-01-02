//! agent-CLI: an agent in the terminal, for a model that runs on this machine. The whole session is in main, step by
//! step, and each step is a function it calls.

use std::env;
use std::fs::File;

use agent_cli::agent::conversation::Conversation;
use agent_cli::agent::prompt::read_system_prompt;
use agent_cli::arguments::{Arguments, read_arguments};
use agent_cli::commands::{is_command, load_model, run_command};
use agent_cli::config::{Settings, load_settings};
use agent_cli::history::queries::History;
use agent_cli::inference::generation::LocalModel;
use agent_cli::inference::memory::wait_for_memory;
use agent_cli::inference::model::Model;
use agent_cli::paths::home_folder;
use agent_cli::rag::embeddings::EmbeddingModel;
use agent_cli::resume::resume_conversation;
use agent_cli::screen::background::{Happening, Screen};
use agent_cli::tools::toolbox::Toolbox;
use agent_cli::turn::{check_the_task_replied, generate_reply, recall_earlier_turns, run_tools};
use agent_cli::{AppResult, Failure};

/// Run the session: open the screen, load the model and answer each message of the user until they quit. Leaving main
/// also ends the servers that hold the models.
fn main() -> Result<(), Failure> {
    let arguments = read_arguments();
    let settings = load_settings()?;
    let toolbox = open_toolbox(&arguments)?;
    let mut conversation = start_conversation(&settings)?;
    let mut model = LocalModel::new(&settings.model_path); //model infos
    let screen = match &arguments.task {
        Some(prompt) => Screen::without_terminal(prompt)?,
        None => Screen::open(model.name())?, //load the screen
    };
    if arguments.resumes {
        resume_conversation(&mut conversation, &toolbox, &screen)?;
    }
    // Kept until the end of main, so that only one task runs at a time.
    let _task_lock = wait_if_it_is_a_task(&arguments, &settings)?;
    load_model(&mut model, &screen)?; //actually load the model

    while let Some(message) = screen.wait_for_message() {
        if is_command(&message) {
            run_command(&message, &mut model, &screen);
            continue;
        }
        conversation.cut_oldest_turns_if_full(model.context_limit());
        conversation.add_message(message);
        recall_earlier_turns(&mut conversation, &screen);
        while let Some(reply) = generate_reply(&mut model, &mut conversation, &toolbox, &screen) {
            conversation.add_reply(&reply);
            if !reply.asks_for_tools() {
                break;
            }
            let results = run_tools(&reply.tool_calls, &toolbox, &screen);
            conversation.add_results(results);
        }
        let end = conversation.save_turn();
        if arguments.task.is_some() {
            check_the_task_replied(&end)?;
        }
        screen.show(Happening::TurnEnded { end, tokens_in_context: conversation.tokens_in_context });
    }

    screen.close()?;
    Ok(())
}

/// Return the tools, which act from the folder the user called agentcli in, as a command typed there would. A task
/// gets no tool to schedule another.
fn open_toolbox(arguments: &Arguments) -> AppResult<Toolbox> {
    let toolbox = Toolbox::new(&env::current_dir()?)?;
    Ok(if arguments.task.is_some() { toolbox.without_scheduling() } else { toolbox })
}

/// Make a task wait for its turn and for the memory of the model, and return what makes the next one wait.
fn wait_if_it_is_a_task(arguments: &Arguments, settings: &Settings) -> AppResult<Option<File>> {
    match &arguments.task {
        Some(_) => Ok(Some(wait_for_memory(&settings.model_path)?)),
        None => Ok(None),
    }
}

/// Return a new conversation with the system prompt configured, saved in the history of the current folder. It recalls
/// earlier turns when an embedding model is configured.
fn start_conversation(settings: &Settings) -> AppResult<Conversation> {
    let system_prompt = read_system_prompt(settings.system_prompt_path.as_deref())?;
    let history_file = home_folder()?.join(".agent-cli").join("history.db");
    let history = History::new(&history_file, &env::current_dir()?)?;
    let embedding_model = settings.embedding_model_path.as_deref().map(EmbeddingModel::new);
    Ok(Conversation::new(system_prompt, history, embedding_model))
}
