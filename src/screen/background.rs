//! The screen as main uses it: a thread of its own draws it and answers the keys while main runs the session. Main
//! tells it what to show, and waits for the user only where the session cannot go on without them.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{Builder, JoinHandle};

use ratatui::crossterm::event::{self, Event};

use crate::AppResult;
use crate::agent::conversation::TurnEnd;
use crate::history::queries::SavedConversation;
use crate::screen::app::App;
use crate::screen::messages::Tone;
use crate::screen::terminal::TerminalInUse;
use crate::stop::StopFlag;
use crate::tools::tool::ToolResult;
use crate::tools::toolbox::ToolUse;

/// What reaches the screen, one after the other: what the user does in the terminal, and what main tells it.
pub enum Happening {
    /// The user pressed a key, moved the mouse, pasted text or resized the terminal.
    Terminal(Event),
    /// The terminal cannot be read any more, for this reason.
    TerminalLost(String),
    /// Main waits for the user to choose one of these conversations, or none.
    ListOpened(Vec<SavedConversation>, Sender<SavedConversation>),
    /// The user's message of a turn read back from the history.
    SavedMessage(String),
    /// This earlier conversation was all shown, and goes on from here.
    Resumed(SavedConversation),
    LoadingModel,
    /// The model of this name is ready to reply, with a context of this many tokens.
    ModelLoaded {
        name: String,
        context_tokens: u64,
    },
    /// Main waits for the user to send a message, or to quit.
    WaitingForMessage,
    /// What the model wrote since the last piece.
    Piece(String),
    /// A reply asked for a tool: the call as the user sees it, before it is allowed and run.
    ToolStarted(ToolUse),
    /// Main waits for the user to say whether the tool that started last may run.
    PermissionNeeded(Sender<bool>),
    /// The tool that started last ended, run or not.
    ToolEnded(ToolResult),
    TurnEnded {
        end: TurnEnd,
        tokens_in_context: u64,
    },
    /// A line of the session itself.
    Notice(String, Tone),
    SessionEnded,
}

/// The screen while main has it. Dropping it gives the terminal back.
pub struct Screen {
    happenings: Sender<Happening>,
    /// The messages the user sends, which end when they quit.
    messages: Receiver<String>,
    /// Asked by the user, or by a tool they refused: the model is asked for nothing more, and no tool runs.
    pub stop_requested: StopFlag,
    /// The thread that draws, until main waits for its end.
    thread: Option<JoinHandle<AppResult<()>>>,
}

impl Screen {
    /// Take the terminal over, and start the thread that draws in it and the one that reads the keys.
    pub fn open(modelo: String) -> AppResult<Screen> {
        let (happenings, happenings_received) = channel();
        let (send_message, messages) = channel();
        let stop_requested = StopFlag::default();
        let app = App::new(modelo, stop_requested.clone(), send_message, happenings_received)?;
        let terminal = TerminalInUse::take_over()?;
        let thread = Builder::new().name("screen".to_string()).spawn(move || app.run(terminal))?;
        // From here on, leaving early also ends the thread.
        let screen = Screen { happenings: happenings.clone(), messages, stop_requested, thread: Some(thread) };
        Builder::new().name("keyboard".to_string()).spawn(move || read_the_terminal(&happenings))?;
        Ok(screen)
    }

    /// Return the screen of a scheduled task: with no terminal, and with the prompt as the only message.
    pub fn without_terminal(prompt: &str) -> AppResult<Screen> {
        let (happenings, happenings_received) = channel();
        let (send_message, messages) = channel();
        send_message.send(prompt.to_string())?;
        let thread =
            Builder::new().name("task".to_string()).spawn(move || answer_for_the_user(&happenings_received))?;
        Ok(Screen { happenings, messages, stop_requested: StopFlag::default(), thread: Some(thread) })
    }

    /// Return a screen in no terminal, what main tells it, and the way to send main the messages of the user.
    #[cfg(test)]
    pub fn for_a_test() -> (Screen, Receiver<Happening>, Sender<String>) {
        let (happenings, happenings_received) = channel();
        let (send_message, messages) = channel();
        let screen = Screen { happenings, messages, stop_requested: StopFlag::default(), thread: None };
        (screen, happenings_received, send_message)
    }

    /// Tell the screen what happened, for it to show.
    pub fn show(&self, happening: Happening) {
        // It only fails when the screen is gone, and then there is no one to tell.
        let _ = self.happenings.send(happening);
    }

    /// Show a line of the session itself.
    pub fn notice(&self, text: &str, tone: Tone) {
        self.show(Happening::Notice(text.to_string(), tone));
    }

    /// Let the user type, and wait for the message or the command they send. None when they quit.
    pub fn wait_for_message(&self) -> Option<String> {
        self.show(Happening::WaitingForMessage);
        self.messages.recv().ok()
    }

    /// Open the list of those conversations, and wait for the one the user chooses. None when they choose none.
    pub fn choose_conversation(&self, conversations: Vec<SavedConversation>) -> Option<SavedConversation> {
        let (choose, choice) = channel();
        self.show(Happening::ListOpened(conversations, choose));
        choice.recv().ok()
    }

    /// Ask whether the tool that started last may run, and wait for the answer.
    pub fn user_allows_the_tool(&self) -> bool {
        let (give_the_answer, answer) = channel();
        self.show(Happening::PermissionNeeded(give_the_answer));
        // A question that ends with no answer, because the user stopped the turn or quit, is a refusal.
        answer.recv().unwrap_or(false)
    }

    /// Give the terminal back, and return the error that ended the screen, if one did.
    pub fn close(mut self) -> AppResult<()> {
        self.end()
    }

    /// End the thread that draws, which gives the terminal back, and return how it ended.
    fn end(&mut self) -> AppResult<()> {
        self.show(Happening::SessionEnded);
        let Some(thread) = self.thread.take() else {
            return Ok(());
        };
        match thread.join() {
            Ok(ending) => ending,
            Err(_) => Err("the screen broke, as told above".into()),
        }
    }
}

impl Drop for Screen {
    /// Give the terminal back when an error ends main, so that the error is shown in it.
    fn drop(&mut self) {
        // An error of the screen matters less than the one that ends main.
        let _ = self.end();
    }
}

/// Allow every tool of a scheduled task, as no one is there to be asked, and return why its turn failed, if it did.
fn answer_for_the_user(happenings: &Receiver<Happening>) -> AppResult<()> {
    for happening in happenings {
        match happening {
            Happening::PermissionNeeded(answer) => answer.send(true)?,
            Happening::TurnEnded { end: TurnEnd::Failed(reason), .. } => return Err(reason.into()),
            Happening::TurnEnded { end: TurnEnd::MessageTooLong, .. } => {
                return Err("the prompt of the task does not fit in the context of the model".into());
            }
            Happening::SessionEnded => break,
            _ => {}
        }
    }
    Ok(())
}

/// Send the screen what the user does in the terminal, for as long as the program runs.
fn read_the_terminal(happenings: &Sender<Happening>) {
    loop {
        let event = match event::read() {
            Ok(event) => event,
            Err(error) => {
                let _ = happenings.send(Happening::TerminalLost(error.to_string()));
                return;
            }
        };
        if happenings.send(Happening::Terminal(event)).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread::spawn;

    use super::*;

    /// A question that nobody answers is a refusal, so nothing runs without a yes.
    #[test]
    fn question_with_no_answer_is_a_refusal() {
        let (screen, happenings, _messages) = Screen::for_a_test();
        drop(happenings);
        assert!(!screen.user_allows_the_tool());
    }

    /// A task gives main its prompt and then the end, allows every tool, and tells why its turn failed.
    #[test]
    fn task_runs_one_message_and_allows_every_tool() {
        for (end, told) in [(TurnEnd::Finished, Ok(())), (TurnEnd::Failed("broken".into()), Err("broken".to_string()))]
        {
            let screen = Screen::without_terminal("do it").unwrap();
            assert_eq!(screen.wait_for_message(), Some("do it".to_string()));
            assert!(screen.user_allows_the_tool() && screen.user_allows_the_tool());
            screen.show(Happening::TurnEnded { end, tokens_in_context: 0 });
            assert_eq!(screen.wait_for_message(), None);
            assert_eq!(screen.close().map_err(|error| error.to_string()), told);
        }
    }

    /// A session whose screen failed ends with the error, and not as one the user closed.
    #[test]
    fn closing_tells_what_ended_the_screen() {
        let closed_after = |thread: JoinHandle<AppResult<()>>| {
            let (mut screen, _happenings, _messages) = Screen::for_a_test();
            screen.thread = Some(thread);
            screen.close().map_err(|error| error.to_string())
        };
        assert_eq!(closed_after(spawn(|| Ok(()))), Ok(()));
        assert_eq!(closed_after(spawn(|| Err("no terminal".into()))), Err("no terminal".to_string()));
        assert_eq!(closed_after(spawn(|| panic!("broken"))), Err("the screen broke, as told above".to_string()));
    }
}
