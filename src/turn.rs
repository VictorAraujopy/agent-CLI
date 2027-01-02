//! The steps of a turn, which main calls one after the other: the search of earlier turns, each reply of the model and
//! the tools it asks for. Each step shows on the screen what it does.

use crate::AppResult;
use crate::agent::conversation::{Conversation, TurnEnd};
use crate::inference::model::{Model, ModelError, Reply, ToolCall};
use crate::screen::background::{Happening, Screen};
use crate::screen::messages::Tone;
use crate::tools::tool::{Ending, ToolResult};
use crate::tools::toolbox::{ToolUse, Toolbox};

#[cfg(test)]
mod tests;

/// Bring to the turn the earlier turns closest to its message. With no embedding model configured, none is searched.
pub fn recall_earlier_turns(conversation: &mut Conversation, screen: &Screen) {
    match conversation.closest_earlier_turns(&screen.stop_requested) {
        Ok(excerpts) if excerpts.is_empty() => {}
        Ok(excerpts) => {
            screen.notice(&format!("earlier turns recalled: {}", excerpts.len()), Tone::Muted);
            conversation.add_recalled(excerpts);
        }
        // The search only adds to the turn, so no failure of it, of its model or of the history, ends the turn.
        Err(error) => screen.notice(&format!("earlier turns not searched: {error}"), Tone::Warning),
    }
}

/// Return the next reply of the model, showing each piece as it is written. None ends the turn: the user stopped it
/// between two replies, or the model could not reply, and then the conversation keeps why.
pub fn generate_reply(
    model: &mut dyn Model,
    conversation: &mut Conversation,
    toolbox: &Toolbox,
    screen: &Screen,
) -> Option<Reply> {
    if screen.stop_requested.was_asked() {
        // A turn stopped before its first reply keeps an empty one, as a reply stopped at once does.
        return if conversation.turn_has_replies() { None } else { Some(Reply::default()) };
    }
    let mut result = ask_the_model(model, conversation, toolbox, screen);
    while does_not_fit(&result) && conversation.leave_something_out() {
        result = ask_the_model(model, conversation, toolbox, screen);
    }
    match result {
        Ok(reply) => Some(reply),
        Err(error) => {
            conversation.end_turn_without_a_reply(error);
            None
        }
    }
}

/// Send the conversation to the model with the tools it may ask for, and return its reply.
fn ask_the_model(
    model: &mut dyn Model,
    conversation: &Conversation,
    toolbox: &Toolbox,
    screen: &Screen,
) -> Result<Reply, ModelError> {
    let mut show_piece = |piece: &str| screen.show(Happening::Piece(piece.to_string()));
    model.reply(&conversation.messages_to_send(), &toolbox.schemas(), &screen.stop_requested, &mut show_piece)
}

/// Tell whether the model refused the conversation because it takes more than its context.
fn does_not_fit(result: &Result<Reply, ModelError>) -> bool {
    matches!(result, Err(ModelError::ContextFull(_)))
}

/// Run each call the user allows, showing it before and after, and return what each one gave, with the id of the call.
pub fn run_tools(calls: &[ToolCall], toolbox: &Toolbox, screen: &Screen) -> Vec<(String, ToolResult)> {
    let mut results = Vec::new();
    for call in calls {
        let tool_use = toolbox.read(&call.name, &call.arguments);
        screen.show(Happening::ToolStarted(tool_use.clone()));
        let result = result_of(&tool_use, toolbox, screen);
        screen.show(Happening::ToolEnded(result.clone()));
        results.push((call.id.clone(), result));
    }
    results
}

/// Run the call if the turn goes on and the user allows it; a refusal stops the turn.
fn result_of(tool_use: &ToolUse, toolbox: &Toolbox, screen: &Screen) -> ToolResult {
    if screen.stop_requested.was_asked() {
        return ToolResult {
            text: "Not run: the turn was stopped before this call.".to_string(),
            summary: "not run".to_string(),
            ending: Ending::NotRun,
        };
    }
    if tool_use.asks_permission && !screen.user_allows_the_tool() {
        screen.stop_requested.ask();
        let denial = "The user did not allow this call. Do not try it again: wait for the user's next message.";
        return ToolResult { text: denial.to_string(), summary: "denied".to_string(), ending: Ending::Denied };
    }
    toolbox.run(tool_use, &screen.stop_requested)
}

/// Return an error when the turn of a scheduled task got no reply, as no screen shows it and the history has no trace.
pub fn check_the_task_replied(end: &TurnEnd) -> AppResult<()> {
    match end {
        TurnEnd::Finished | TurnEnd::Cut => Ok(()),
        TurnEnd::MessageTooLong => Err("the task did not run: its prompt does not fit in the model's context".into()),
        TurnEnd::Failed(reason) => Err(format!("the task failed: {reason}").into()),
    }
}
