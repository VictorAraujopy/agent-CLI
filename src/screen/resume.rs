//! The list that agentcli -r opens over the screen: the earlier conversations of the folder, to continue one.

use std::sync::mpsc::Sender;

use ratatui::buffer::Buffer;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::widgets::{Block, BorderType, Padding, Widget};

use crate::history::queries::SavedConversation;
use crate::screen::rows::{Piece, Row, wrap};
use crate::screen::scroll::Scroll;
use crate::screen::theme;

/// The earlier conversations of the folder, the newest first, with one of them highlighted.
pub struct ConversationPicker {
    conversations: Vec<SavedConversation>,
    /// Where the choice goes. Main waits for it, and dropping the list tells it that none was chosen.
    choose: Sender<SavedConversation>,
    highlighted: usize,
    /// The rows of the list, each with the number of the conversation it belongs to.
    rows: Vec<(usize, Row)>,
    pub scroll: Scroll,
    /// Where the list was drawn last.
    list_area: Rect,
}

impl ConversationPicker {
    /// Return the list of those conversations with the first one highlighted.
    pub fn new(conversations: Vec<SavedConversation>, choose: Sender<SavedConversation>) -> ConversationPicker {
        ConversationPicker {
            conversations,
            choose,
            highlighted: 0,
            rows: Vec::new(),
            scroll: Scroll::default(),
            list_area: Rect::default(),
        }
    }

    /// Choose the conversation highlighted, which ends the list.
    pub fn choose_the_highlighted(self) {
        // It only fails when main has ended, and then nothing is resumed.
        let _ = self.choose.send(self.conversations[self.highlighted].clone());
    }

    /// Highlight the conversation under the mouse, and tell whether there is one.
    pub fn point_at(&mut self, mouse: Position) -> bool {
        if !self.list_area.contains(mouse) {
            return false;
        }
        let row = self.scroll.top + usize::from(mouse.y - self.list_area.y);
        match self.rows.get(row) {
            Some((conversation, _)) => {
                self.highlighted = *conversation;
                true
            }
            None => false,
        }
    }

    /// Move the highlight with the keys of a list. Past the last conversation comes the first one.
    pub fn press(&mut self, key: KeyCode) {
        let last = self.conversations.len() - 1;
        let page = self.scroll.height.max(1);
        self.highlighted = match key {
            KeyCode::Up if self.highlighted == 0 => last,
            KeyCode::Down if self.highlighted == last => 0,
            KeyCode::Up => self.highlighted - 1,
            KeyCode::Down => self.highlighted + 1,
            KeyCode::PageUp => self.highlighted.saturating_sub(page),
            KeyCode::PageDown => (self.highlighted + page).min(last),
            KeyCode::Home => 0,
            KeyCode::End => last,
            _ => return,
        };
        self.show_the_highlighted();
    }

    /// Bring the rows of the conversation highlighted into view.
    fn show_the_highlighted(&mut self) {
        let mut rows = self.rows.iter().map(|(conversation, _)| *conversation);
        let Some(first) = rows.position(|conversation| conversation == self.highlighted) else {
            return;
        };
        let count = self.rows[first..].partition_point(|(conversation, _)| *conversation == self.highlighted);
        self.scroll.show(first..first + count);
    }
}

/// Drawing.
impl ConversationPicker {
    /// Draw the title, the list and the keys that work in a box in the middle of the area.
    pub fn draw(&mut self, area: Rect, buffer: &mut Buffer) {
        let width = area.width.min(100);
        // The border, the free row inside it, the title, the keys and a blank row beside each of them.
        let rows_around_the_list = 8;
        let longest_list = usize::from(area.height.saturating_sub(rows_around_the_list).min(20));
        self.lay_out(usize::from(width), longest_list);
        let list_height = self.scroll.height as u16;
        let border = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(theme::CRIMSON)
            .padding(Padding::symmetric(2, 1));
        let height = area.height.min(list_height + rows_around_the_list);
        let place =
            Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height - height) / 2, width, height };
        let parts = [1, 1, list_height, 1, 1].map(Constraint::Length);
        let [title, _, list, _, keys] = Layout::vertical(parts).areas(border.inner(place));
        border.render(place, buffer);
        let bold = Style::new().fg(theme::PAPER_WHITE).add_modifier(Modifier::BOLD);
        text_row("earlier conversations in this folder", bold).draw(title, buffer);
        self.draw_list(list, buffer);
        let hint = Style::new().fg(theme::HINT);
        text_row("↑↓ choose   enter continues   esc starts a new one", hint).draw(keys, buffer);
    }

    /// Make the rows of the list for a box of that width, and count how many are in view.
    fn lay_out(&mut self, width: usize, longest_list: usize) {
        // The border, the two free columns inside it and one more in the list, on each side.
        let width_of_the_text = width.saturating_sub(8);
        self.rows = self.rows_of_the_list(width_of_the_text);
        if self.rows.len() > longest_list {
            let width_beside_the_bar = width_of_the_text.saturating_sub(2);
            self.rows = self.rows_of_the_list(width_beside_the_bar);
        }
        self.scroll.rows = self.rows.len();
        self.scroll.height = self.rows.len().min(longest_list);
        self.scroll.go_to(self.scroll.top);
    }

    /// Return the rows of every conversation: when it was last touched, to the minute, and its title.
    fn rows_of_the_list(&self, width: usize) -> Vec<(usize, Row)> {
        let mut rows = Vec::new();
        for (number, conversation) in self.conversations.iter().enumerate() {
            let (date_style, title_style) = if number == self.highlighted {
                let chosen = Style::new().bg(theme::CRIMSON).add_modifier(Modifier::BOLD);
                (chosen.fg(theme::CHOSEN_DATE), chosen.fg(theme::CHOSEN_TEXT))
            } else {
                let other = Style::new().bg(theme::LIST_BACKGROUND);
                (other.fg(theme::LIST_DATE), other.fg(theme::PAPER_WHITE))
            };
            let last_touched: String = conversation.updated_at.chars().take(16).collect();
            let text =
                [Piece::new(&last_touched, date_style), Piece::new(&format!("   {}", conversation.title), title_style)];
            for mut row in wrap(&text, width) {
                row.pieces.push(Piece::spaces(width.saturating_sub(row.width()), title_style));
                rows.push((number, row));
            }
        }
        rows
    }

    /// Draw the part of the list that is in view, with one free column on each side and the bar when it does not fit.
    fn draw_list(&mut self, area: Rect, buffer: &mut Buffer) {
        self.list_area = area;
        buffer.set_style(area, Style::new().bg(theme::LIST_BACKGROUND));
        let inside = area.inner(ratatui::layout::Margin::new(1, 0));
        for ((_, row), place) in self.rows.iter().skip(self.scroll.top).zip(inside.rows()) {
            row.draw(place, buffer);
        }
        let bar = Rect { x: inside.right().saturating_sub(2), width: 2, ..inside };
        self.scroll.draw_bar(bar, buffer);
    }
}

/// Return a row with that text.
fn text_row(text: &str, style: Style) -> Row {
    Row::new(vec![Piece::new(text, style)])
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use super::*;

    /// Return a list of that many conversations, titled by their number.
    fn picker(count: i64) -> ConversationPicker {
        let mut conversations = Vec::new();
        for id in 0..count {
            conversations.push(SavedConversation {
                id,
                title: format!("question {id}"),
                updated_at: "2026-11-20 14:03:22".to_string(),
                tokens_in_context: 5,
            });
        }
        ConversationPicker::new(conversations, channel().0)
    }

    /// Draw the list in a terminal of that size, and return its lines.
    fn drawn(picker: &mut ConversationPicker, width: u16, height: u16) -> Vec<String> {
        let mut buffer = Buffer::empty(Rect::new(0, 0, width, height));
        picker.draw(buffer.area, &mut buffer);
        let rows = buffer.content.chunks(usize::from(width));
        rows.map(|row| row.iter().map(|cell| cell.symbol()).collect()).collect()
    }

    /// The keys move the highlight, which goes around at both ends and stays in view.
    #[test]
    fn keys_move_the_highlight() {
        let mut picker = picker(30);
        drawn(&mut picker, 80, 20);
        for (key, highlighted, top) in [
            (KeyCode::Up, 29, 18),
            (KeyCode::Down, 0, 0),
            (KeyCode::PageDown, 12, 1),
            (KeyCode::PageUp, 0, 0),
            (KeyCode::End, 29, 18),
            (KeyCode::Up, 28, 18),
            (KeyCode::Home, 0, 0),
            (KeyCode::Char('x'), 0, 0),
        ] {
            picker.press(key);
            assert_eq!((picker.highlighted, picker.scroll.top), (highlighted, top), "{key:?}");
        }
    }

    /// Each conversation shows when it was last touched, and one with a long title takes more than one row.
    #[test]
    fn list_shows_the_date_and_the_title() {
        let mut picker = picker(2);
        picker.conversations[0].title = "a title that does not fit in one row".to_string();
        let lines = drawn(&mut picker, 52, 14);
        assert!(lines[5].starts_with("│   2026-11-20 14:03   a title that does not fit"));
        assert!(lines[6].starts_with("│   in one row "));
        assert!(lines[7].starts_with("│   2026-11-20 14:03   question 1 "));
        assert!(picker.point_at(Position::new(20, 7)) && picker.highlighted == 1);
        assert!(picker.point_at(Position::new(20, 6)) && picker.highlighted == 0);
        assert!(!picker.point_at(Position::new(20, 9)));
    }
}
