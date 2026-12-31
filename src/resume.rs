//! What agentcli -r starts with: the user chooses an earlier conversation of the folder, and it goes on from there.

use crate::AppResult;
use crate::agent::conversation::Conversation;
use crate::history::queries::SavedTurn;
use crate::inference::model::Message;
use crate::screen::background::{Happening, Screen};
use crate::screen::messages::Tone;
use crate::tools::toolbox::Toolbox;

#[cfg(test)]
mod tests;

/// Let the user choose an earlier conversation of the folder, and bring it back to the model and to the screen. With
/// none to choose, or none chosen, a new one starts.
pub fn resume_conversation(conversation: &mut Conversation, toolbox: &Toolbox, screen: &Screen) -> AppResult<()> {
    let earlier_conversations = conversation.history.conversations_in_folder()?;
    if earlier_conversations.is_empty() {
        screen.notice("no earlier conversation in this folder: a new one starts", Tone::Muted);
        return Ok(());
    }
    let Some(chosen) = screen.choose_conversation(earlier_conversations) else {
        return Ok(());
    };
    for turn in conversation.resume(&chosen)? {
        show_saved_turn(turn, toolbox, screen);
    }
    screen.show(Happening::Resumed(chosen));
    Ok(())
}

/// Show a turn read back from the history as it was shown when it ran: the message, the replies and their tools.
fn show_saved_turn(mut turn: SavedTurn, toolbox: &Toolbox, screen: &Screen) {
    for message in turn.messages {
        match message {
            Message::User(text) => screen.show(Happening::SavedMessage(text)),
            Message::Assistant { content, tool_calls } => {
                if !content.is_empty() {
                    screen.show(Happening::Piece(content));
                }
                for call in tool_calls {
                    screen.show(Happening::ToolStarted(toolbox.read(&call.name, &call.arguments)));
                    // The file is outside the program: a call kept with no result is shown without one.
                    if let Some(result) = turn.tool_results.remove(&call.id) {
                        screen.show(Happening::ToolEnded(result));
                    }
                }
            }
            Message::System(_) | Message::Tool { .. } => {}
        }
    }
}
