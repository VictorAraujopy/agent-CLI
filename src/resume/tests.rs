//! Tests for the start with -r: what comes back of the conversation chosen, to the model and to the screen.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::thread::{self, JoinHandle};

use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::agent::conversation::TurnEnd;
use crate::history::queries::History;
use crate::inference::model::Reply;
use crate::testing::{call, exchange, told_to};
use crate::tools::tool::{Ending, ToolResult};

/// Return a folder with two earlier conversations: the older one ran two tools, one of them kept with no result.
fn folder_with_a_past() -> TempDir {
    let folder = tempfile::tempdir().unwrap();
    let tool_calls = vec![
        call("c1", "read_file", json!({"path": "notes.txt"})),
        call("c2", "read_file", json!({"path": "other.txt"})),
    ];
    let result = ToolResult { text: "secret".into(), summary: "1 line".into(), ending: Ending::Done };
    let turn = vec![
        Message::User("Read my notes".to_string()),
        Message::Assistant { content: "Reading.".to_string(), tool_calls },
        Message::Tool { call_id: "c1".to_string(), content: "secret".to_string() },
        exchange("", "All read.").remove(1),
    ];
    history_of(&folder).save_turn(&turn, &HashMap::from([("c1".to_string(), result)]), 60).unwrap();
    history_of(&folder).save_turn(&exchange("Another subject", "ok"), &HashMap::new(), 20).unwrap();
    folder
}

/// Return the history of the folder, kept inside it.
fn history_of(folder: &TempDir) -> Arc<History> {
    Arc::new(History::new(&folder.path().join("history.db"), folder.path()).unwrap())
}

/// Start a user who chooses the conversation of that number in the list, or none, and gives the screen back.
fn user_who_chooses(happenings: Receiver<Happening>, number: Option<usize>) -> JoinHandle<Receiver<Happening>> {
    thread::spawn(move || {
        let Ok(Happening::ListOpened(conversations, choose)) = happenings.recv() else {
            panic!("the list was not opened first");
        };
        if let Some(number) = number {
            choose.send(conversations[number].clone()).unwrap();
        }
        happenings
    })
}

/// The conversation chosen comes back to the screen, with its tools, and to the model, and goes on in the history.
#[test]
fn conversation_chosen_goes_on() {
    let folder = folder_with_a_past();
    let mut conversation = Conversation::new("Be brief.".to_string(), history_of(&folder), None);
    let (screen, happenings, _messages) = Screen::for_a_test();
    // The list has the newest one first.
    let user = user_who_chooses(happenings, Some(1));
    resume_conversation(&mut conversation, &Toolbox::new(folder.path()).unwrap(), &screen).unwrap();
    let expected = [
        "message Read my notes",
        "piece Reading.",
        "started read_file notes.txt",
        "ended done: 1 line",
        "started read_file other.txt",
        "piece All read.",
        "resumed Read my notes",
    ];
    assert_eq!(told_to(&user.join().unwrap()), expected);
    assert_eq!((conversation.messages_to_send().len(), conversation.tokens_in_context), (5, 60));

    conversation.add_message("Go on".to_string());
    conversation.add_reply(&Reply::default());
    assert_eq!(conversation.save_turn(), TurnEnd::Finished);
    let conversations = history_of(&folder).conversations_in_folder().unwrap();
    assert_eq!((conversations.len(), conversations[0].title.as_str()), (2, "Read my notes"));
    assert_eq!(history_of(&folder).resume(conversations[0].id).unwrap().len(), 2);
}

/// With no conversation chosen, or none to choose, a new one starts, and only the second case has something to tell.
#[test]
fn new_conversation_starts_when_none_is_chosen() {
    let folder = folder_with_a_past();
    let mut conversation = Conversation::new("Be brief.".to_string(), history_of(&folder), None);
    let (screen, happenings, _messages) = Screen::for_a_test();
    let user = user_who_chooses(happenings, None);
    resume_conversation(&mut conversation, &Toolbox::new(folder.path()).unwrap(), &screen).unwrap();
    assert!(told_to(&user.join().unwrap()).is_empty() && conversation.messages_to_send().len() == 1);

    let empty_folder = tempfile::tempdir().unwrap();
    let mut conversation = Conversation::new("Be brief.".to_string(), history_of(&empty_folder), None);
    let (screen, happenings, _messages) = Screen::for_a_test();
    resume_conversation(&mut conversation, &Toolbox::new(empty_folder.path()).unwrap(), &screen).unwrap();
    assert_eq!(told_to(&happenings), ["Muted: no earlier conversation in this folder: a new one starts"]);
}
