//! The app: what the screen shows now, and what it does with each key and with what main tells it. The session itself
//! runs in main, which gets from here the messages of the user, their choices and their request to stop.

use std::env;
use std::mem;
use std::process::exit;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use ratatui::Frame;
use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;

use crate::AppResult;
use crate::agent::conversation::TurnEnd;
use crate::commands::{completions, is_command};
use crate::history::queries::SavedConversation;
use crate::inference::catalog::Catalog;
use crate::paths::home_folder;
use crate::screen::app::mouse::Held;
use crate::screen::background::Happening;
use crate::screen::banner::Banner;
use crate::screen::conversation_view::ConversationView;
use crate::screen::message_box::MessageBox;
use crate::screen::messages::{Block, Tone, ToolOnScreen};
use crate::screen::resume::ConversationPicker;
use crate::screen::status::{ContextInUse, draw_status};
use crate::screen::terminal::{TerminalInUse, copy, open_in_the_browser};
use crate::screen::theme;
use crate::stop::StopFlag;
use crate::tools::tool::ToolResult;

mod mouse;
#[cfg(test)]
mod tests;

/// The session on the screen.
pub struct App {
    /// The models the commands can choose, for the message box to suggest them.
    catalog: Arc<Catalog>,
    stop_requested: StopFlag,
    /// Where the messages of the user go to main. They end with the app, which tells main that the user quit.
    messages: Sender<String>,
    happenings: Receiver<Happening>,
    activity: Activity,
    /// The turn started last, to take it off the screen when the conversation does not keep it.
    last_turn: TurnOnScreen,
    view: ConversationView,
    message_box: MessageBox,
    tokens_in_context: u64,
    context: ContextInUse,
    /// The list of the earlier conversations, while the user has not chosen one.
    picker: Option<ConversationPicker>,
    /// What the button of the mouse is holding.
    held: Option<Held>,
    /// What was copied last, for ctrl+v.
    copied: String,
    /// Whether the user pressed ctrl+c with nothing to copy, as someone who wants to leave does.
    tells_how_to_quit: bool,
    opened_at: Instant,
    /// What to do outside of the screen, in order.
    errands: Vec<Errand>,
    /// How the screen ended, once it did.
    ending: Option<AppResult<()>>,
}

/// What main is doing now.
enum Activity {
    LoadingModel,
    WaitingForMessage,
    RunningCommand,
    Generating,
    /// Main waits for the answer, which goes through what is held here.
    WaitingForPermission(Sender<bool>),
    /// The user asked to close while a model loads, which cannot be stopped.
    Closing,
    /// The user asked to close during a turn, which has to be saved first.
    ClosingAfterTheTurn,
}

/// A turn as the screen started it.
#[derive(Default)]
struct TurnOnScreen {
    user_text: String,
    /// How many blocks the conversation had before the turn.
    blocks_before: usize,
}

/// Something the user asked for that happens outside of the screen.
#[derive(Clone, Debug, PartialEq)]
enum Errand {
    Copy(String),
    OpenInTheBrowser(String),
    /// End the program without waiting for main.
    LeaveNow,
}

impl Activity {
    /// Return what the message box says meanwhile.
    fn hint(&self) -> &'static str {
        match self {
            Activity::LoadingModel => "Loading the model…",
            Activity::WaitingForMessage | Activity::RunningCommand => "Type a message",
            Activity::Generating => "Generating…",
            Activity::WaitingForPermission(_) => "Answer above: may the tool run?",
            Activity::Closing => "Closing as soon as the model is loaded…",
            Activity::ClosingAfterTheTurn => "Closing as soon as the turn is saved…   ctrl+q closes now",
        }
    }
}

impl App {
    /// Return the screen of a session that starts: main tells it the rest, and gets the messages of the user from it.
    pub fn new(
        catalog: Arc<Catalog>,
        stop_requested: StopFlag,
        messages: Sender<String>,
        happenings: Receiver<Happening>,
    ) -> AppResult<App> {
        let banner = Banner::new(&env::current_dir()?, &home_folder()?);
        Ok(App {
            catalog,
            stop_requested,
            messages,
            happenings,
            activity: Activity::LoadingModel,
            last_turn: TurnOnScreen::default(),
            view: ConversationView::new(banner)?,
            message_box: MessageBox::new(),
            tokens_in_context: 0,
            context: ContextInUse::default(),
            picker: None,
            held: None,
            copied: String::new(),
            tells_how_to_quit: false,
            opened_at: Instant::now(),
            errands: Vec::new(),
            ending: None,
        })
    }

    /// Keep the terminal up to date with what happens, until the user quits or main ends the session.
    pub fn run(mut self, mut terminal: TerminalInUse) -> AppResult<()> {
        loop {
            terminal.draw(|frame| self.draw(frame))?;
            if self.is_waiting_for_a_message() {
                terminal.place_the_hidden_cursor(self.message_box.cursor_on_the_screen())?;
            }
            self.handle_what_comes_next();
            for errand in mem::take(&mut self.errands) {
                match errand {
                    Errand::Copy(text) => copy(&text),
                    Errand::OpenInTheBrowser(address) => open_in_the_browser(&address),
                    Errand::LeaveNow => {
                        drop(terminal);
                        // Main would close the model, but it is still busy with what the user does not wait for.
                        self.catalog.close();
                        exit(0);
                    }
                }
            }
            if let Some(ending) = self.ending.take() {
                return ending;
            }
        }
    }

    /// Wait for something to happen and handle it, with all that came with it. When nothing does, return in time for
    /// the next movement of the butterfly.
    pub fn handle_what_comes_next(&mut self) {
        let mut next = self.happenings.recv_timeout(Duration::from_millis(50)).ok();
        while let Some(happening) = next {
            self.handle(happening);
            next = self.happenings.try_recv().ok();
        }
        self.scroll_while_selecting();
    }

    /// Change the screen with one thing that happened.
    fn handle(&mut self, happening: Happening) {
        match happening {
            Happening::Terminal(Event::Key(key)) => self.press(key),
            Happening::Terminal(Event::Mouse(mouse)) => self.use_the_mouse(mouse),
            Happening::Terminal(Event::Paste(text)) => self.paste(&text),
            // The size is read again each time the screen is drawn.
            Happening::Terminal(_) => {}
            Happening::TerminalLost(reason) => {
                self.ending = Some(Err(format!("the terminal cannot be read: {reason}").into()));
            }
            Happening::ListOpened(conversations, choose) => {
                self.picker = Some(ConversationPicker::new(conversations, choose));
            }
            Happening::SavedMessage(text) => self.view.add(Block::UserMessage(text)),
            Happening::Resumed(conversation) => self.continue_from(&conversation),
            Happening::LoadingModel => self.wait_for_the_model(),
            Happening::ModelLoaded { name, context_tokens } => self.use_model(name, context_tokens),
            Happening::WaitingForMessage => self.let_the_user_type(),
            Happening::Piece(piece) => self.view.add_piece(&piece),
            Happening::ToolStarted(tool_use) => self.view.add(Block::Tool(ToolOnScreen::new(tool_use))),
            Happening::PermissionNeeded(answer) => self.ask_about_the_tool(answer),
            Happening::ToolEnded(result) => self.show_the_result(result),
            Happening::TurnEnded { end, tokens_in_context } => self.finish_the_turn(end, tokens_in_context),
            Happening::Notice(text, tone) => self.notice(&text, tone),
            Happening::SessionEnded => self.ending = Some(Ok(())),
        }
    }

    /// Tell whether the user can type.
    pub fn is_waiting_for_a_message(&self) -> bool {
        matches!(self.activity, Activity::WaitingForMessage)
    }

    /// Draw the conversation, the message box under it and the status line at the bottom.
    pub fn draw(&mut self, frame: &mut Frame) {
        let whole = frame.area();
        let buffer = frame.buffer_mut();
        buffer.set_style(whole, Style::new().fg(theme::PAPER_WHITE).bg(theme::BACKGROUND));
        // One free row at the top, two columns at the left and one at the right.
        let inside = Rect::new(2, 1, whole.width.saturating_sub(3), whole.height.saturating_sub(1));
        if let Some(picker) = &mut self.picker {
            picker.draw(inside, buffer);
            return;
        }
        // A narrow terminal has no room for the context and the keys on one row.
        let status_height = if whole.width < 80 { 2 } else { 1 };
        let parts = [Constraint::Fill(1), Constraint::Length(3), Constraint::Length(status_height)];
        let [conversation, message_box, status] = Layout::vertical(parts).areas(inside);
        self.view.draw(conversation, self.opened_at.elapsed(), buffer);
        let without_the_scroll_bar = Rect { width: message_box.width.saturating_sub(1), ..message_box };
        let is_locked = !self.is_waiting_for_a_message();
        self.message_box.draw(self.activity.hint(), is_locked, without_the_scroll_bar, buffer);
        let one_column_in = Rect { x: status.x + 1, width: status.width.saturating_sub(3), ..status };
        draw_status(self.context, self.keys_that_work(), one_column_in, buffer);
    }

    /// Return the keys that work now: esc only does while a turn runs.
    fn keys_that_work(&self) -> &'static str {
        match self.activity {
            _ if self.tells_how_to_quit => "press ctrl+q to quit",
            Activity::Generating | Activity::WaitingForPermission(_) => "esc stop  ctrl+q quit",
            _ => "ctrl+q quit",
        }
    }
}

/// What the user does.
impl App {
    /// Do what the key does now, which depends on what main is doing.
    fn press(&mut self, key: KeyEvent) {
        self.tells_how_to_quit = false;
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('q') if control => self.quit(),
            KeyCode::Char('c') if control => self.copy_what_is_selected(),
            _ if self.picker.is_some() => self.press_on_the_list(key.code),
            KeyCode::Esc => self.stop_the_turn(),
            KeyCode::Char('y') if !control => self.answer_or_type(true, key),
            KeyCode::Char('n') if !control => self.answer_or_type(false, key),
            _ if !self.is_waiting_for_a_message() => {}
            KeyCode::Enter => self.send_the_message(),
            KeyCode::Char('x') if control => self.cut(),
            KeyCode::Char('v') if control => self.message_box.insert(&self.copied),
            _ => self.type_in_the_box(key),
        }
    }

    /// Give the key to the message box, which leaves nothing selected in the conversation.
    fn type_in_the_box(&mut self, key: KeyEvent) {
        self.view.select_nothing();
        self.message_box.press(key);
    }

    /// Move in the list of conversations, choose the one highlighted, or close the list to start a new one.
    fn press_on_the_list(&mut self, key: KeyCode) {
        match key {
            KeyCode::Enter => self.choose_the_highlighted(),
            KeyCode::Esc => self.picker = None,
            _ => {
                if let Some(picker) = &mut self.picker {
                    picker.press(key);
                }
            }
        }
    }

    /// Close the list and tell main which conversation goes on: the one highlighted.
    fn choose_the_highlighted(&mut self) {
        if let Some(picker) = self.picker.take() {
            picker.choose_the_highlighted();
        }
    }

    /// Put the text pasted in the message box, up to the end of its first line, as the box has only one.
    fn paste(&mut self, text: &str) {
        if self.is_waiting_for_a_message() {
            self.message_box.insert(text.lines().next().unwrap_or_default());
        }
    }

    /// Copy what is selected, in the message box or in the conversation. With nothing selected, tell how to quit.
    fn copy_what_is_selected(&mut self) {
        let mut selected = self.message_box.text_selected();
        if selected.is_empty() {
            selected = self.view.text_selected().unwrap_or_default();
        }
        if selected.is_empty() {
            self.tells_how_to_quit = true;
            return;
        }
        self.copied = selected.clone();
        self.errands.push(Errand::Copy(selected));
    }

    /// Copy what is selected in the message box, and take it out.
    fn cut(&mut self) {
        if !self.message_box.text_selected().is_empty() {
            self.copy_what_is_selected();
            self.message_box.insert("");
        }
    }

    /// Send main what was typed: a command, or the message that starts a turn, which is shown in the conversation.
    fn send_the_message(&mut self) {
        let user_text = self.message_box.text().trim().to_string();
        if user_text.is_empty() {
            return;
        }
        self.message_box.set_text("");
        self.view.follow_the_end();
        if is_command(&user_text) {
            self.activity = Activity::RunningCommand;
        } else {
            self.last_turn = TurnOnScreen { user_text: user_text.clone(), blocks_before: self.view.count_of_blocks() };
            self.view.add(Block::UserMessage(user_text.clone()));
            self.activity = Activity::Generating;
            // Here, and not in main, which could then forget a stop asked before it starts the turn.
            self.stop_requested.clear();
        }
        // It only fails when main has ended, and then main ends the screen too.
        let _ = self.messages.send(user_text);
    }

    /// Answer whether the tool may run or, when nothing was asked, type the letter.
    fn answer_or_type(&mut self, may_run: bool, key: KeyEvent) {
        if let Activity::WaitingForPermission(answer) = &self.activity {
            // It only fails when main has ended, and then no tool runs.
            let _ = answer.send(may_run);
            self.take_the_question_off();
        } else if self.is_waiting_for_a_message() {
            self.type_in_the_box(key);
        }
    }

    /// End the turn: the reply being written, the tool running and the question waiting. What was done stays.
    fn stop_the_turn(&mut self) {
        self.stop_requested.ask();
        if matches!(self.activity, Activity::WaitingForPermission(_)) {
            self.take_the_question_off();
        }
    }

    /// Stop showing the question about the tool. If it was not answered, main takes that as a no.
    fn take_the_question_off(&mut self) {
        if let Some(tool) = self.view.last_tool() {
            tool.is_asking = false;
        }
        self.activity = Activity::Generating;
    }

    /// Close the screen. While a model loads or a turn runs, close as soon as main is done with it.
    fn quit(&mut self) {
        match self.activity {
            // The list is open before any model is, so main has nothing to be waited for.
            _ if self.picker.is_some() => self.errands.push(Errand::LeaveNow),
            Activity::WaitingForMessage => self.ending = Some(Ok(())),
            Activity::LoadingModel | Activity::RunningCommand | Activity::Closing => self.activity = Activity::Closing,
            Activity::Generating | Activity::WaitingForPermission(_) => {
                self.stop_the_turn();
                self.activity = Activity::ClosingAfterTheTurn;
            }
            Activity::ClosingAfterTheTurn => self.errands.push(Errand::LeaveNow),
        }
    }
}

/// What main tells.
impl App {
    /// Tell whether the user asked to close, and only waits for main.
    fn is_closing(&self) -> bool {
        matches!(self.activity, Activity::Closing | Activity::ClosingAfterTheTurn)
    }

    /// Lock the message box while a model loads.
    fn wait_for_the_model(&mut self) {
        if !self.is_closing() {
            self.activity = Activity::LoadingModel;
        }
    }

    /// Show the name and the context of the model that was loaded.
    fn use_model(&mut self, name: String, context_tokens: u64) {
        let replaced = self.view.banner.model_name.replace(name.clone());
        self.view.banner.context_tokens = Some(context_tokens);
        self.show_context_in_use();
        self.message_box.completions = completions(&self.catalog);
        if replaced.is_some() {
            self.notice(&format!("model: {name}   context: {context_tokens} tokens"), Tone::Muted);
        }
    }

    /// Unlock the message box, now that main is free, or close when that was asked meanwhile.
    fn let_the_user_type(&mut self) {
        if self.is_closing() {
            self.ending = Some(Ok(()));
        } else {
            self.activity = Activity::WaitingForMessage;
        }
    }

    /// Ask under the tool whether it may run.
    fn ask_about_the_tool(&mut self, answer: Sender<bool>) {
        // A turn stopped before the question arrived runs no tool: main takes the lack of an answer as a no.
        if self.stop_requested.was_asked() {
            return;
        }
        if let Some(tool) = self.view.last_tool() {
            tool.is_asking = true;
        }
        self.activity = Activity::WaitingForPermission(answer);
    }

    /// Show under the tool what it gave.
    fn show_the_result(&mut self, result: ToolResult) {
        if let Some(tool) = self.view.last_tool() {
            tool.result = Some(result);
        }
    }

    /// Show how the turn ended, and the context in use after it.
    fn finish_the_turn(&mut self, end: TurnEnd, tokens_in_context: u64) {
        match end {
            TurnEnd::Finished => {}
            TurnEnd::Cut => self.notice("reply cut: the model's context is full", Tone::Muted),
            TurnEnd::MessageTooLong => {
                self.give_the_message_back("message not sent: it does not fit in the model's context", Tone::Warning);
            }
            TurnEnd::Failed(reason) => self.give_the_message_back(&format!("the reply failed: {reason}"), Tone::Error),
        }
        self.tokens_in_context = tokens_in_context;
        self.show_context_in_use();
    }

    /// Take the turn the conversation did not keep off the screen, put its text in the message box and say why.
    fn give_the_message_back(&mut self, reason: &str, tone: Tone) {
        let turn = mem::take(&mut self.last_turn);
        self.view.keep_only(turn.blocks_before);
        self.notice(reason, tone);
        self.message_box.set_text(&turn.user_text);
    }

    /// Show the conversation as going on from where it was.
    fn continue_from(&mut self, conversation: &SavedConversation) {
        self.tokens_in_context = conversation.tokens_in_context;
        self.show_context_in_use();
        self.notice(&format!("continuing: {}", conversation.title), Tone::Muted);
        self.view.follow_the_end();
    }

    /// Show on the status line how much of the model's context the conversation takes, once a model is loaded.
    fn show_context_in_use(&mut self) {
        if let Some(context_tokens) = self.view.banner.context_tokens {
            self.context = ContextInUse::new(self.tokens_in_context, context_tokens);
        }
    }

    /// Add a line of the session itself to the end of the conversation.
    fn notice(&mut self, text: &str, tone: Tone) {
        self.view.add(Block::Notice(text.to_string(), tone));
    }
}
