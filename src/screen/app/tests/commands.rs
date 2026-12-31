//! Tests for the commands on the screen: what the box shows as they are typed, and what they change around it.

use super::*;

/// A command goes to main as it was typed, and is not shown as a message. The box waits for main, with no hint of it.
#[test]
fn command_goes_to_main_and_is_no_message() {
    let mut session = Session::ready();
    session.send("/think off");
    assert_eq!(session.message_sent().as_deref(), Some("/think off"));
    session.send("too early");
    assert!(session.message_sent().is_none() && session.app.view.count_of_blocks() == 0);
    assert!(session.shows("Type a message"));
    session.tell(Happening::WaitingForMessage);
    for message in ["/ what is this", "what is /model"] {
        session.exchange(message, "ok");
        assert_eq!(session.message_sent().as_deref(), Some(message));
        assert!(session.shows(&format!("> {message}")));
    }
}

/// A command looks different while it is typed, and the box offers the rest of it.
#[test]
fn command_is_marked_and_completed() {
    let mut session = Session::ready();
    session.type_text("/mo");
    assert!(session.shows("/model"), "the rest is suggested");
    assert_eq!(session.app.message_box.text(), "/mo");
    assert_ne!(session.color_of("/mo"), theme::PAPER_WHITE);
    session.press(KeyCode::Right);
    assert_eq!(session.app.message_box.text(), "/model");
}

/// While another model loads the box says so, and then the screen names it and counts by its context.
#[test]
fn another_model_takes_the_place_of_the_first() {
    let mut session = Session::ready();
    session.exchange("Hello", "one");
    session.send("/model 2");
    session.tell(Happening::LoadingModel);
    assert!(session.shows("Loading the model…") && session.shows("19%  190 tokens"));
    session.tell(Happening::ModelLoaded { name: "author/other".to_string(), context_tokens: 2000 });
    session.tell(Happening::WaitingForMessage);
    assert!(session.shows("model: author/other   context: 2000 tokens") && session.shows("model      author/other"));
    assert!(session.shows("Type a message") && session.shows("10%  190 tokens"));
}

/// ctrl+q right after a command, before main tells that a model loads, waits for main as well.
#[test]
fn quitting_during_a_command_waits_for_main() {
    let mut session = Session::ready();
    session.send("/model 2");
    session.press_control('q');
    session.tell(Happening::LoadingModel);
    assert!(session.shows("Closing as soon as the model is loaded…") && session.ending().is_none());
    session.tell(Happening::Notice("could not open author/other".to_string(), Tone::Error));
    session.tell(Happening::WaitingForMessage);
    assert_eq!(session.ending(), Some(Ok(())));
}
