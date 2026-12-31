//! Tests for a turn on the screen: the message, the reply as it is written, and each way the turn can end.

use super::*;

/// The message goes to main and is shown with the reply, and the box is empty and ready for the next message.
#[test]
fn enter_sends_the_message_and_shows_the_reply() {
    let mut session = Session::ready();
    session.send("  Hello  ");
    assert_eq!(session.message_sent().as_deref(), Some("Hello"));
    session.tell_piece("Hi ");
    session.tell_piece("there.");
    session.end_the_turn(TurnEnd::Finished);
    assert_eq!(session.rows_from("> Hello", 3), ["  > Hello", "", "    Hi there."]);
    session.type_text("next");
    assert!(session.shows("next"));
}

/// A second enter that comes before the reply ends sends nothing, and spaces alone are not sent.
#[test]
fn enter_sends_only_a_message_and_only_once() {
    let mut session = Session::ready();
    session.send("   ");
    assert!(session.app.is_waiting_for_a_message() && session.app.view.count_of_blocks() == 0);
    session.send("Hello");
    session.press(KeyCode::Enter);
    assert_eq!((session.message_sent().as_deref(), session.message_sent()), (Some("Hello"), None));
}

/// What looks like a mark of style or a tag is shown as it was written, by the user and by the model.
#[test]
fn brackets_are_shown_as_text() {
    let mut session = Session::ready();
    session.exchange("[bold]this[/bold] **that**", "A Vec<T> or a <br> here");
    assert!(session.shows("> [bold]this[/bold] **that**"));
    assert!(session.shows("A Vec<T> or a <br> here"));
}

/// The thinking grows above the reply in a color of its own, also when its tag comes in two pieces.
#[test]
fn thinking_is_shown_apart_and_grows() {
    let mut session = Session::ready();
    session.send("Is it?");
    session.tell_piece("<thi");
    session.tell_piece("nk>\nLet me ");
    assert!(session.shows("    Let me") && !session.shows("<thi"));
    session.tell_piece("see.\n</think>\n\n");
    session.tell_piece("Yes.");
    session.end_the_turn(TurnEnd::Finished);
    assert!(session.place_of("Let me see.").y < session.place_of("Yes.").y);
    assert_ne!(session.color_of("Let me see."), session.color_of("Yes."));
}

/// During a reply nothing can be typed, and esc asks main to stop. The next message starts with no stop asked.
#[test]
fn esc_asks_main_to_stop_the_reply() {
    let mut session = Session::ready();
    session.press(KeyCode::Esc);
    session.send("Count");
    assert!(!session.stop_requested.was_asked(), "an esc from before the turn does not stop it");
    session.type_text("hello");
    assert!(session.shows("Generating…") && session.shows("esc stop  ctrl+q quit") && !session.shows("hello"));
    session.tell_piece("one ");
    session.press(KeyCode::Esc);
    assert!(session.stop_requested.was_asked() && session.shows("Generating…"), "main still has to save the turn");
    session.end_the_turn(TurnEnd::Finished);
    assert!(session.shows("    one") && !session.shows("esc stop"));
}

/// ctrl+q during a reply stops it and closes the screen once the turn is saved, or at once when pressed again.
#[test]
fn quitting_during_a_reply_waits_for_the_turn() {
    let mut session = Session::ready();
    session.send("Count");
    session.press_control('q');
    assert!(session.stop_requested.was_asked());
    assert!(session.shows("Closing as soon as the turn is saved…   ctrl+q closes now"));
    session.tell(Happening::TurnEnded { end: TurnEnd::Finished, tokens_in_context: 5 });
    assert_eq!(session.ending(), None);
    session.tell(Happening::WaitingForMessage);
    assert_eq!(session.ending(), Some(Ok(())));

    let mut session = Session::ready();
    session.send("Count");
    session.press_control('q');
    assert!(session.app.errands.is_empty());
    session.press_control('q');
    assert_eq!(session.app.errands, [Errand::LeaveNow]);
}

/// After a turn the status line shows the tokens of the conversation. A reply cut by a full context is told.
#[test]
fn context_in_use_and_a_cut_reply_are_told() {
    let mut session = Session::ready();
    assert!(session.shows("0%  0 tokens"));
    session.send("Hello");
    session.tell_piece("12345");
    session.end_the_turn(TurnEnd::Cut);
    assert!(session.shows("19%  190 tokens"));
    assert_eq!(session.color_of("reply cut: the model's context is full"), theme::HINT);
}

/// A message the conversation did not keep leaves the screen and goes back to the box, with the reason in its place.
#[test]
fn message_not_answered_is_given_back() {
    let broken = TurnEnd::Failed("the server broke".to_string());
    for (end, reason, color) in [
        (TurnEnd::MessageTooLong, "message not sent: it does not fit in the model's context", theme::WARNING),
        (broken, "the reply failed: the server broke", theme::ERROR),
    ] {
        let mut session = Session::ready();
        session.send("a question");
        session.tell_piece("some text");
        session.end_the_turn(end);
        assert_eq!((session.color_of(reason), session.app.view.count_of_blocks()), (color, 1));
        assert_eq!(session.app.message_box.text(), "a question");
        session.type_text("!");
        assert_eq!(session.app.message_box.text(), "a question!", "the cursor is at the end");
    }
}

/// A short conversation starts at the top. A long one follows its end, unless the user scrolled up to read.
#[test]
fn conversation_follows_its_end_unless_the_user_reads_above() {
    let mut session = Session::ready();
    let banner = session.place_of("model      a-model");
    session.send("Write");
    session.tell_piece("line\n\nline\n\n");
    assert_eq!(session.place_of("model      a-model"), banner);
    session.tell_piece(&"line\n\n".repeat(30));
    session.rows();
    assert_eq!(session.app.view.scroll.top, session.app.view.scroll.last_top());
    session.use_mouse(MouseEventKind::ScrollUp, Position::new(10, 10));
    let top = session.app.view.scroll.top;
    session.tell_piece(&"line\n\n".repeat(8));
    session.end_the_turn(TurnEnd::Finished);
    session.rows();
    assert_eq!(session.app.view.scroll.top, top);
    session.send("More");
    session.rows();
    assert_eq!(session.app.view.scroll.top, session.app.view.scroll.last_top(), "a new message goes to the end");
}

/// Each line of the session itself has the color of its tone.
#[test]
fn notices_have_the_color_of_their_tone() {
    let mut session = Session::ready();
    for (tone, color) in [(Tone::Muted, theme::HINT), (Tone::Warning, theme::WARNING), (Tone::Error, theme::ERROR)] {
        let text = format!("a {tone:?} line");
        session.tell(Happening::Notice(text.clone(), tone));
        assert_eq!(session.color_of(&text), color);
    }
}
