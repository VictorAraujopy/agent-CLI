//! Tests for the start with -r: the list of the earlier conversations of the folder, and the one that comes back.

use std::sync::mpsc::TryRecvError;

use super::*;
use crate::tools::tool::Ending;

/// Return two conversations, as main gets them from the history: the newest one first.
pub fn earlier_conversations() -> Vec<SavedConversation> {
    let mut conversations = Vec::new();
    for (id, title, tokens_in_context) in [(2, "Another subject", 20), (1, "Read my notes", 60)] {
        let (title, updated_at) = (title.to_string(), "2026-11-20 14:03:22".to_string());
        conversations.push(SavedConversation { id, title, updated_at, tokens_in_context });
    }
    conversations
}

/// Return a session that shows the list, and what main gets of the choice.
fn session_with_the_list() -> (Session, Receiver<SavedConversation>) {
    let mut session = Session::opened();
    let (choose, choice) = channel();
    session.tell(Happening::ListOpened(earlier_conversations(), choose));
    (session, choice)
}

/// The keys of the list move in it, any other one does nothing, and enter tells main the conversation chosen.
#[test]
fn conversation_is_chosen_with_the_keys() {
    let (mut session, choice) = session_with_the_list();
    assert!(session.place_of("Another subject").y < session.place_of("Read my notes").y);
    session.type_text("yn");
    session.press(KeyCode::Down);
    assert_eq!(choice.try_recv(), Err(TryRecvError::Empty));
    session.press(KeyCode::Enter);
    assert_eq!(choice.try_recv().unwrap().title, "Read my notes");
    assert!(!session.shows("enter continues"));
}

/// A click chooses too, and one outside of the list chooses nothing.
#[test]
fn conversation_is_chosen_with_the_mouse() {
    let (mut session, choice) = session_with_the_list();
    let on_the_title = session.place_of("earlier conversations in this folder");
    session.use_mouse(MouseEventKind::Down(MouseButton::Left), on_the_title);
    assert!(session.shows("enter continues") && choice.try_recv() == Err(TryRecvError::Empty));
    let on_a_conversation = session.place_of("Read my notes");
    session.use_mouse(MouseEventKind::Down(MouseButton::Left), on_a_conversation);
    assert_eq!(choice.try_recv().unwrap().title, "Read my notes");
}

/// With esc main is told that none was chosen. With ctrl+q the program ends there, as nothing was opened yet.
#[test]
fn list_can_be_left() {
    let (mut session, choice) = session_with_the_list();
    session.press(KeyCode::Esc);
    assert!(choice.try_recv() == Err(TryRecvError::Disconnected) && !session.shows("Read my notes"));
    let (mut session, _choice) = session_with_the_list();
    session.press_control('q');
    assert_eq!(session.app.errands, [Errand::LeaveNow]);
}

/// The conversation comes back as it was shown, and its tokens once the model says its context.
#[test]
fn conversation_that_goes_on_is_shown_as_it_was() {
    let mut session = Session::opened();
    session.tell(Happening::SavedMessage("Read my notes".to_string()));
    session.tell_piece("Reading.");
    session.tell(Happening::ToolStarted(tool_use("read_file", json!({"path": "notes.txt"})).0));
    let result = ToolResult { text: "old\n".into(), summary: "1 line".into(), ending: Ending::Done };
    session.tell(Happening::ToolEnded(result));
    session.tell(Happening::ToolStarted(tool_use("read_file", json!({"path": "other.txt"})).0));
    session.tell_piece("All read.");
    session.tell(Happening::Resumed(earlier_conversations().remove(1)));
    session.tell(Happening::LoadingModel);
    let expected = [
        "  > Read my notes",
        "",
        "    Reading.",
        "",
        "    ● read_file  notes.txt",
        "      ⎿ 1 line",
        "",
        "    ● read_file  other.txt",
        "",
        "    All read.",
        "",
        "    continuing: Read my notes",
    ];
    assert_eq!(session.rows_from("> Read my notes", 12), expected);
    assert!(session.shows("Loading the model…") && !session.shows("60 tokens"));
    session.tell(Happening::ModelLoaded { name: "a-model".to_string(), context_tokens: 1000 });
    assert!(session.shows("6%  60 tokens"));
}
