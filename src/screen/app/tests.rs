//! Tests for the screen: the test plays the user, with keys and mouse, and main on the other side, and what the
//! terminal would show is read.

use std::sync::mpsc::channel;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Position;
use ratatui::style::Color;
use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::testing::{ScriptedModel, call};
use crate::tools::toolbox::Toolbox;

mod commands;
mod mouse;
mod resume;
mod tools;
mod turns;

/// The screen of a session, on a terminal that exists only in memory.
struct Session {
    app: App,
    terminal: Terminal<TestBackend>,
    /// What main gets from the screen.
    messages: Receiver<String>,
    stop_requested: StopFlag,
}

impl Session {
    /// Open the screen as it is before main tells it anything.
    fn opened() -> Session {
        let catalog = Catalog::new(vec![
            ("a-model".to_string(), Box::new(|| Ok(Arc::new(ScriptedModel::saying(&[]))))),
            ("author/other".to_string(), Box::new(|| Err("the server did not answer".into()))),
        ]);
        let (send_message, messages) = channel();
        let stop_requested = StopFlag::default();
        let app = App::new(Arc::new(catalog), stop_requested.clone(), send_message, channel().1).unwrap();
        Session { app, terminal: Terminal::new(TestBackend::new(100, 40)).unwrap(), messages, stop_requested }
    }

    /// Open the screen with a model loaded, where the user can type.
    fn ready() -> Session {
        let mut session = Session::opened();
        session.app.catalog.open("a-model").unwrap();
        session.tell(Happening::ModelLoaded { name: "a-model".to_string(), context_tokens: 1000 });
        session.tell(Happening::WaitingForMessage);
        session
    }

    /// Tell the screen what happened, as main does.
    fn tell(&mut self, happening: Happening) {
        self.app.handle(happening);
    }

    /// Tell the screen a piece of the reply.
    fn tell_piece(&mut self, piece: &str) {
        self.tell(Happening::Piece(piece.to_string()));
    }

    /// Tell the screen that the turn ended, and that main waits for the next message.
    fn end_the_turn(&mut self, end: TurnEnd) {
        self.tell(Happening::TurnEnded { end, tokens_in_context: 190 });
        self.tell(Happening::WaitingForMessage);
    }

    /// Send the message and get that reply to it.
    fn exchange(&mut self, user_text: &str, answer: &str) {
        self.send(user_text);
        self.tell_piece(answer);
        self.end_the_turn(TurnEnd::Finished);
    }

    /// Return the message that main got, if any.
    fn message_sent(&self) -> Option<String> {
        self.messages.try_recv().ok()
    }

    /// Draw the screen and return the text of its rows.
    fn rows(&mut self) -> Vec<String> {
        self.terminal.draw(|frame| self.app.draw(frame)).unwrap();
        let buffer = self.terminal.backend().buffer();
        let mut rows = Vec::new();
        for row in buffer.content.chunks(usize::from(buffer.area.width)) {
            let text: String = row.iter().map(|cell| cell.symbol()).collect();
            rows.push(text.trim_end().to_string());
        }
        rows
    }

    /// Return that many rows of the screen, from the one with the text on.
    fn rows_from(&mut self, text: &str, count: usize) -> Vec<String> {
        let first_row = usize::from(self.place_of(text).y);
        self.rows()[first_row..first_row + count].to_vec()
    }

    /// Tell whether the text is on one of the rows of the screen.
    fn shows(&mut self, text: &str) -> bool {
        self.rows().iter().any(|row| row.contains(text))
    }

    /// Return where the text is on the screen, when only characters of one column come before it.
    fn place_of(&mut self, text: &str) -> Position {
        for (y, row) in self.rows().iter().enumerate() {
            if let Some((before, _)) = row.split_once(text) {
                return Position::new(before.chars().count() as u16, y as u16);
            }
        }
        panic!("{text} is not on the screen:\n{}", self.rows().join("\n"));
    }

    /// Return the color of the text on the screen.
    fn color_of(&mut self, text: &str) -> Color {
        let place = self.place_of(text);
        self.terminal.backend().buffer()[place].fg
    }

    /// Press a key.
    fn press(&mut self, key: KeyCode) {
        self.tell(Happening::Terminal(Event::Key(KeyEvent::from(key))));
    }

    /// Press a letter with ctrl held.
    fn press_control(&mut self, letter: char) {
        self.tell(Happening::Terminal(Event::Key(KeyEvent::new(KeyCode::Char(letter), KeyModifiers::CONTROL))));
    }

    /// Type the text, one key at a time.
    fn type_text(&mut self, text: &str) {
        for letter in text.chars() {
            self.press(KeyCode::Char(letter));
        }
    }

    /// Type the text and send it.
    fn send(&mut self, text: &str) {
        self.type_text(text);
        self.press(KeyCode::Enter);
    }

    /// Do that with the mouse in that place.
    fn use_mouse(&mut self, kind: MouseEventKind, place: Position) {
        let event = MouseEvent { kind, column: place.x, row: place.y, modifiers: KeyModifiers::NONE };
        self.tell(Happening::Terminal(Event::Mouse(event)));
    }

    /// Hold the button of the mouse in one place and let it go in the other.
    fn drag_the_mouse(&mut self, from: Position, to: Position) {
        self.use_mouse(MouseEventKind::Down(MouseButton::Left), from);
        self.use_mouse(MouseEventKind::Drag(MouseButton::Left), to);
        self.use_mouse(MouseEventKind::Up(MouseButton::Left), to);
    }

    /// Return how the screen ended, with the reason when it was an error, or None while it goes on.
    fn ending(&self) -> Option<Result<(), String>> {
        let ending = self.app.ending.as_ref()?;
        Some(ending.as_ref().map(|_| ()).map_err(|error| error.to_string()))
    }
}

/// Return the call of a tool as the toolbox of an empty folder reads it, and the folder.
fn tool_use(name: &str, arguments: serde_json::Value) -> (crate::tools::toolbox::ToolUse, TempDir) {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("notes.txt"), "old\n").unwrap();
    let call = call("c1", name, arguments);
    (Toolbox::new(folder.path()).unwrap().read(&call.name, &call.arguments), folder)
}

/// Until the model is loaded the box cannot be typed in and says why. Then it can, and the banner names the model.
#[test]
fn message_box_is_locked_until_the_model_is_loaded() {
    let mut session = Session::opened();
    session.tell(Happening::LoadingModel);
    session.type_text("hello");
    assert!(session.shows("Loading the model…") && session.shows("ctrl+q quit"));
    assert!(!session.shows("hello") && !session.shows("a-model"));
    session.tell(Happening::ModelLoaded { name: "a-model".to_string(), context_tokens: 1000 });
    session.tell(Happening::WaitingForMessage);
    assert!(session.shows("Type a message") && session.shows("model      a-model"));
    assert!(session.shows("context    1000 tokens") && session.shows("0%  0 tokens"));
    session.type_text("hello");
    assert!(session.shows("hello"));
}

/// The load cannot be stopped, so a quit asked meanwhile says so, and closes the screen when main is free.
#[test]
fn quitting_while_the_model_loads_waits_for_it() {
    let mut session = Session::opened();
    session.press_control('q');
    session.press_control('q');
    session.tell(Happening::LoadingModel);
    assert!(session.shows("Closing as soon as the model is loaded…") && session.app.errands.is_empty());
    session.tell(Happening::ModelLoaded { name: "a-model".to_string(), context_tokens: 1000 });
    assert_eq!(session.ending(), None);
    session.tell(Happening::WaitingForMessage);
    assert_eq!(session.ending(), Some(Ok(())));
}

/// With main waiting for a message, ctrl+q closes the screen at once.
#[test]
fn quitting_closes_the_screen() {
    let mut session = Session::ready();
    session.press_control('q');
    assert_eq!(session.ending(), Some(Ok(())));
}

/// The screen also ends when main does, and with the reason when the terminal is gone.
#[test]
fn screen_ends_with_main_and_with_the_terminal() {
    let mut session = Session::opened();
    session.tell(Happening::SessionEnded);
    assert_eq!(session.ending(), Some(Ok(())));
    let mut session = Session::ready();
    session.tell(Happening::TerminalLost("it was closed".to_string()));
    assert_eq!(session.ending(), Some(Err("the terminal cannot be read: it was closed".to_string())));
}

/// Nothing on the screen assumes a size: any terminal can be drawn on, however small, in any moment of a session.
#[test]
fn screen_of_any_size_is_drawn() {
    let markdown = "# T\n\n- a\n  1. b\n\n> q\n\n|a|b|\n|-|-|\n|long words here|c|\n\n```py\nx = 1\n```\n\n日本 end";
    let (edit, _folder) = tool_use("edit_file", json!({"path": "notes.txt", "old_text": "old", "new_text": "new"}));
    let mut session = Session::ready();
    session.exchange("a question", markdown);
    session.type_text("a long message, that does not fit in a narrow box");
    let mut with_the_list = Session::opened();
    let (choose, _choice) = channel();
    with_the_list.tell(Happening::ListOpened(resume::earlier_conversations(), choose));
    for is_asking in [false, true] {
        if is_asking {
            session.press(KeyCode::Enter);
            session.tell(Happening::ToolStarted(edit.clone()));
            session.tell(Happening::PermissionNeeded(channel().0));
            assert!(session.shows("allow?"));
        }
        for width in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 40, 79, 80, 120] {
            for height in [0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 20, 60] {
                for drawn in [&mut session, &mut with_the_list] {
                    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
                    terminal.draw(|frame| drawn.app.draw(frame)).unwrap();
                    let place = Position::new(width / 2, height / 2);
                    drawn.use_mouse(MouseEventKind::ScrollDown, place);
                    drawn.use_mouse(MouseEventKind::Moved, place);
                }
                session.drag_the_mouse(Position::new(width, 0), Position::new(0, height));
            }
        }
    }
}
