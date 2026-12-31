//! Tests for the tools on the screen: what is shown of each one, and what main gets when the user is asked.

use std::sync::mpsc::TryRecvError;

use super::*;
use crate::tools::tool::Ending;

/// Return the result of a tool as the screen shows it.
fn result(summary: &str, ending: Ending) -> ToolResult {
    ToolResult { text: String::new(), summary: summary.to_string(), ending }
}

/// Return a session on the question of whether "old" may be changed to "new" in notes.txt, and the answer main gets.
fn asked_about_an_edit() -> (Session, Receiver<bool>) {
    let (edit, _folder) = tool_use("edit_file", json!({"path": "notes.txt", "old_text": "old", "new_text": "new"}));
    let mut session = Session::ready();
    session.send("Fix it");
    session.tell(Happening::ToolStarted(edit));
    let (give_the_answer, answer) = channel();
    session.tell(Happening::PermissionNeeded(give_the_answer));
    assert!(session.shows("allow?"));
    (session, answer)
}

/// The tool comes after the reply that asked for it, with how it ended, and the next reply after the tool.
#[test]
fn tool_is_shown_between_the_replies() {
    let mut session = Session::ready();
    session.send("Read it");
    session.tell_piece("Let me.");
    session.tell(Happening::ToolStarted(tool_use("read_file", json!({"path": "notes.txt"})).0));
    session.tell(Happening::ToolEnded(result("2 lines", Ending::Done)));
    session.tell_piece("Done.");
    let expected = ["    Let me.", "", "    ● read_file  notes.txt", "      ⎿ 2 lines", "", "    Done."];
    assert_eq!(session.rows_from("Let me.", 6), expected);
}

/// A change is shown and asked about before it is made, and y answers that it may be.
#[test]
fn change_is_asked_about_and_allowed_with_y() {
    let (mut session, answer) = asked_about_an_edit();
    assert_eq!((session.color_of("- old"), session.color_of("+ new")), (theme::ERROR, theme::SUCCESS));
    assert!(session.shows("Answer above: may the tool run?") && session.shows("esc stop  ctrl+q quit"));
    session.type_text("hello");
    session.press(KeyCode::Enter);
    assert_eq!((answer.try_recv(), session.app.message_box.text().as_str()), (Err(TryRecvError::Empty), ""));
    session.press(KeyCode::Char('y'));
    assert!(answer.try_recv() == Ok(true) && !session.shows("allow?") && session.shows("Generating…"));
}

/// With n main gets a no. With esc, or closing the screen, it gets no answer and a request to stop.
#[test]
fn change_is_refused_with_n_esc_or_ctrl_q() {
    for (refusal, expected) in
        [("n", Ok(false)), ("esc", Err(TryRecvError::Disconnected)), ("ctrl+q", Err(TryRecvError::Disconnected))]
    {
        let (mut session, answer) = asked_about_an_edit();
        match refusal {
            "n" => session.press(KeyCode::Char('n')),
            "esc" => session.press(KeyCode::Esc),
            _ => session.press_control('q'),
        }
        assert_eq!(answer.try_recv(), expected, "{refusal}");
        assert_eq!(session.stop_requested.was_asked(), refusal != "n");
        assert!(!session.shows("allow?"));
    }
}

/// A question that comes after the turn was stopped is not asked, and main gets no answer to it.
#[test]
fn stopped_turn_asks_nothing() {
    let mut session = Session::ready();
    session.send("Fix it");
    session.press(KeyCode::Esc);
    session.tell(Happening::ToolStarted(tool_use("write_file", json!({"path": "a.txt", "content": "hi"})).0));
    let (give_the_answer, answer) = channel();
    session.tell(Happening::PermissionNeeded(give_the_answer));
    assert!(!session.shows("allow?") && answer.try_recv() == Err(TryRecvError::Disconnected));
}

/// Each way a tool can end has its color.
#[test]
fn result_has_the_color_of_how_it_ended() {
    let mut session = Session::ready();
    session.send("Run it");
    for (summary, ending, color) in
        [("exit code 3", Ending::Failed, theme::ERROR), ("denied", Ending::Denied, theme::WARNING)]
    {
        session.tell(Happening::ToolStarted(tool_use("run_command", json!({"command": "false"})).0));
        session.tell(Happening::ToolEnded(result(summary, ending)));
        assert_eq!(session.color_of(summary), color);
    }
}
