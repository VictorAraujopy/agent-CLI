//! Tests for the mouse and the clipboard: selecting and copying, links and the scroll bar.

use super::*;

const PRESSED: MouseEventKind = MouseEventKind::Down(MouseButton::Left);
const MOVED_PRESSED: MouseEventKind = MouseEventKind::Drag(MouseButton::Left);
const RELEASED: MouseEventKind = MouseEventKind::Up(MouseButton::Left);

/// Return a session whose reply has more rows than the screen.
fn session_with_a_long_reply() -> Session {
    let mut session = Session::ready();
    session.exchange("Write", &"line\n\n".repeat(60));
    session.rows();
    session
}

/// Text under the mouse is selected, across rows too, and ctrl+c copies it as it was written. A click lets it go.
#[test]
fn text_of_the_conversation_is_copied() {
    let mut session = Session::ready();
    session.exchange("Hello", "First words.\n\nSecond words.");
    let (from, to) = (session.place_of("words."), session.place_of("Second"));
    session.drag_the_mouse(from, Position::new(to.x + 5, to.y));
    session.rows();
    assert_eq!(session.terminal.backend().buffer()[from].bg, theme::SELECTION);
    session.press_control('c');
    assert_eq!(session.app.errands, [Errand::Copy("words.\n\nSecond".to_string())]);
    session.drag_the_mouse(to, to);
    session.press_control('c');
    assert_eq!(session.app.errands.len(), 1, "nothing is selected any more");
}

/// ctrl+c with nothing selected tells how to quit, until the next key.
#[test]
fn copying_nothing_tells_how_to_quit() {
    let mut session = Session::ready();
    session.press_control('c');
    assert!(session.shows("press ctrl+q to quit") && session.ending().is_none() && session.app.errands.is_empty());
    session.type_text("a");
    assert!(!session.shows("press ctrl+q to quit"));
}

/// The text of the message box is selected, cut and pasted. Selecting there lets go of the conversation, and back.
#[test]
fn text_of_the_message_box_is_cut_and_pasted() {
    let mut session = Session::ready();
    session.exchange("Hello", "A reply.");
    session.type_text("one two three");
    let in_the_reply = session.place_of("A reply.");
    session.drag_the_mouse(in_the_reply, Position::new(in_the_reply.x + 3, in_the_reply.y));
    assert_eq!(session.app.view.text_selected(), Some("A re".to_string()));
    let two = session.place_of("two");
    session.drag_the_mouse(two, Position::new(two.x + 4, two.y));
    assert_eq!(session.app.view.text_selected(), None);
    session.press_control('x');
    assert_eq!(session.app.errands, [Errand::Copy("two ".to_string())]);
    session.press(KeyCode::Home);
    session.press_control('v');
    assert_eq!(session.app.message_box.text(), "two one three");
    session.tell(Happening::Terminal(Event::Paste("first line\nsecond line".to_string())));
    assert_eq!(session.app.message_box.text(), "two first lineone three", "the box has one line");
    session.press_control('a');
    session.drag_the_mouse(in_the_reply, in_the_reply);
    assert_eq!(session.app.message_box.text_selected(), "");
}

/// A click on a link opens its address, and selecting its text does not.
#[test]
fn click_opens_a_link() {
    let mut session = Session::ready();
    session.exchange("Hello", "Look [at this](https://a.b/c) or not.");
    let link = session.place_of("at this");
    session.drag_the_mouse(link, Position::new(link.x + 6, link.y));
    session.drag_the_mouse(session.app.view.area.as_position(), session.app.view.area.as_position());
    assert!(session.app.errands.is_empty());
    session.drag_the_mouse(link, link);
    assert_eq!(session.app.errands, [Errand::OpenInTheBrowser("https://a.b/c".to_string())]);
}

/// The wheel moves two rows, a click on the bar moves a page, and its thumb follows the mouse.
#[test]
fn conversation_is_scrolled_with_the_mouse() {
    let mut session = session_with_a_long_reply();
    let area = session.app.view.area;
    let (page, last_top) = (session.app.view.scroll.height, session.app.view.scroll.last_top());
    session.use_mouse(MouseEventKind::ScrollUp, Position::new(10, 10));
    assert_eq!(session.app.view.scroll.top, last_top - 2);
    session.use_mouse(MouseEventKind::ScrollDown, Position::new(10, 10));
    assert_eq!(session.app.view.scroll.top, last_top);
    let (top_of_the_bar, end_of_the_bar) =
        (Position::new(area.right(), area.top()), Position::new(area.right(), area.bottom() - 1));
    session.drag_the_mouse(top_of_the_bar, top_of_the_bar);
    assert_eq!(session.app.view.scroll.top, last_top - page);
    session.use_mouse(PRESSED, end_of_the_bar);
    assert_eq!(session.app.view.scroll.top, last_top);
    session.use_mouse(RELEASED, end_of_the_bar);
    session.drag_the_mouse(end_of_the_bar, top_of_the_bar);
    assert_eq!(session.app.view.scroll.top, 0);
    session.drag_the_mouse(top_of_the_bar, end_of_the_bar);
    assert_eq!(session.app.view.scroll.top, last_top);
}

/// A selection taken over the edge of the conversation scrolls it, and reaches what was out of view.
#[test]
fn selecting_over_the_edge_scrolls() {
    let mut session = session_with_a_long_reply();
    let last_top = session.app.view.scroll.last_top();
    session.use_mouse(PRESSED, Position::new(6, 20));
    session.use_mouse(MOVED_PRESSED, Position::new(6, 0));
    for _ in 0..5 {
        session.app.handle_what_comes_next();
        session.rows();
    }
    assert_eq!(session.app.view.scroll.top, last_top - 10);
    session.use_mouse(RELEASED, Position::new(6, 0));
    let lines_selected = session.app.view.text_selected().unwrap().matches("line").count();
    assert!(lines_selected > 13, "{lines_selected} lines: 20 rows were in view above the start, and 10 more came");
    let top = session.app.view.scroll.top;
    session.app.handle_what_comes_next();
    assert_eq!(session.app.view.scroll.top, top, "the button is up");
}
