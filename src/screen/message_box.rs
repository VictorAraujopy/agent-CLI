//! The message box: the line where the user types, with its cursor, its selection and the rest of a command.

use std::ops::Range;
use std::time::Instant;

use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Position, Rect, Size};
use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, BorderType, Widget};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::commands::is_command;
use crate::screen::rows::{Piece, Row};
use crate::screen::theme;

/// The line being typed, where the user is in it, and what completes it.
pub struct MessageBox {
    /// What was typed, one element for each character as the user sees it, which may be made of several.
    characters: Vec<String>,
    /// How many characters are before the cursor.
    cursor: usize,
    /// The other end of the selection, or where the cursor is when nothing is selected.
    selection_start: usize,
    /// The first column in view, when the text is longer than the box.
    first_column: usize,
    /// The commands that complete what is typed.
    pub completions: Vec<String>,
    /// When the user last did something in the box: the cursor blinks from then on.
    last_used: Instant,
    /// Where the box was drawn last, and the text in it.
    pub area: Rect,
    text_area: Rect,
}

impl MessageBox {
    /// Return an empty box.
    pub fn new() -> MessageBox {
        MessageBox {
            characters: Vec::new(),
            cursor: 0,
            selection_start: 0,
            first_column: 0,
            completions: Vec::new(),
            last_used: Instant::now(),
            area: Rect::default(),
            text_area: Rect::default(),
        }
    }

    /// Return what was typed.
    pub fn text(&self) -> String {
        self.characters.concat()
    }

    /// Put that text in place of what was typed, with the cursor after it.
    pub fn set_text(&mut self, text: &str) {
        self.select(0..self.characters.len());
        self.insert(text);
    }

    /// Put the text where the cursor is, in place of what is selected.
    pub fn insert(&mut self, text: &str) {
        let inserted: Vec<String> = text.graphemes(true).map(str::to_string).collect();
        let selected = self.selected();
        let end_of_the_text = selected.start + inserted.len();
        self.characters.splice(selected, inserted);
        self.move_to(end_of_the_text, false);
    }

    /// Return the text selected, or none.
    pub fn text_selected(&self) -> String {
        self.characters[self.selected()].concat()
    }

    /// Forget the selection.
    pub fn select_nothing(&mut self) {
        self.selection_start = self.cursor;
    }

    /// Do what a key does in a line of text; a key that does nothing in it is left out.
    pub fn press(&mut self, key: KeyEvent) {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let by_word = key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        let selects = key.modifiers.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Left if by_word => self.move_to(self.start_of_the_word_before(), selects),
            KeyCode::Right if by_word => self.move_to(self.start_of_the_word_after(), selects),
            KeyCode::Left => self.move_left(selects),
            KeyCode::Right => self.move_right(selects),
            KeyCode::Home => self.move_to(0, selects),
            KeyCode::End => self.move_to(self.characters.len(), selects),
            KeyCode::Backspace if by_word => self.delete(self.start_of_the_word_before()..self.cursor),
            KeyCode::Backspace => self.delete(self.cursor.saturating_sub(1)..self.cursor),
            KeyCode::Delete => self.delete(self.cursor..self.cursor + 1),
            KeyCode::Char(letter) if control => self.press_with_control(letter, selects),
            // Terminals send these two for the arrows pressed with the option key of a Mac.
            KeyCode::Char('b') if by_word => self.move_to(self.start_of_the_word_before(), false),
            KeyCode::Char('f') if by_word => self.move_to(self.start_of_the_word_after(), false),
            KeyCode::Char(character) if !by_word => self.insert(&character.to_string()),
            _ => {}
        }
    }

    /// Do what a letter does with control, which is what it does in a shell.
    fn press_with_control(&mut self, letter: char, shift: bool) {
        let end = self.characters.len();
        match letter.to_ascii_lowercase() {
            'a' if shift => self.select(0..end),
            'a' => self.move_to(0, false),
            'e' => self.move_to(end, false),
            'd' => self.delete(self.cursor..self.cursor + 1),
            'h' => self.delete(self.cursor.saturating_sub(1)..self.cursor),
            'k' => self.delete(self.cursor..end),
            'u' => self.delete(0..self.cursor),
            'w' => self.delete(self.start_of_the_word_before()..self.cursor),
            _ => {}
        }
    }

    /// Move the cursor, taking the end of the selection with it or leaving nothing selected.
    fn move_to(&mut self, cursor: usize, selects: bool) {
        self.cursor = cursor.min(self.characters.len());
        if !selects {
            self.selection_start = self.cursor;
        }
        self.last_used = Instant::now();
    }

    /// Move one character to the left, or to the start of what is selected.
    fn move_left(&mut self, selects: bool) {
        let selected = self.selected();
        if selects || selected.is_empty() {
            self.move_to(self.cursor.saturating_sub(1), selects);
        } else {
            self.move_to(selected.start, false);
        }
    }

    /// Move one character to the right, or to the end of what is selected. At the end, take the suggestion.
    fn move_right(&mut self, selects: bool) {
        let selected = self.selected();
        if selects {
            self.move_to(self.cursor + 1, true);
        } else if !selected.is_empty() {
            self.move_to(selected.end, false);
        } else if let Some(suggestion) = self.suggestion() {
            self.insert(&suggestion);
        } else {
            self.move_to(self.cursor + 1, false);
        }
    }

    /// Take those characters out or, when something is selected, take that out instead.
    fn delete(&mut self, characters: Range<usize>) {
        if self.selected().is_empty() {
            self.select(characters);
        }
        self.insert("");
    }

    /// Select those characters, with the cursor after them.
    fn select(&mut self, characters: Range<usize>) {
        self.selection_start = characters.start;
        self.move_to(characters.end, true);
    }

    /// Return the characters selected, whatever way the selection was made.
    fn selected(&self) -> Range<usize> {
        self.selection_start.min(self.cursor)..self.selection_start.max(self.cursor)
    }

    /// Return where the closest word before the cursor starts, or the start of the text.
    fn start_of_the_word_before(&self) -> usize {
        let starts = 1..self.cursor;
        starts.rev().find(|position| self.word_starts_at(*position)).unwrap_or(0)
    }

    /// Return where the next word after the cursor starts, or the end of the text.
    fn start_of_the_word_after(&self) -> usize {
        let end = self.characters.len();
        let mut starts = self.cursor + 1..end;
        starts.find(|position| self.word_starts_at(*position)).unwrap_or(end)
    }

    /// Tell whether a letter comes there after something that is not one.
    fn word_starts_at(&self, position: usize) -> bool {
        is_part_of_a_word(&self.characters[position]) && !is_part_of_a_word(&self.characters[position - 1])
    }

    /// Return what is missing for the text to be the first command that starts with it, when the cursor is at its end.
    fn suggestion(&self) -> Option<String> {
        let typed = self.text();
        if typed.is_empty() || self.cursor < self.characters.len() {
            return None;
        }
        for completion in &self.completions {
            if let Some(rest) = completion.strip_prefix(&typed)
                && !rest.is_empty()
            {
                return Some(rest.to_string());
            }
        }
        None
    }
}

/// Tell whether the character is a letter, a number or an underscore.
fn is_part_of_a_word(character: &str) -> bool {
    character.chars().any(|part| part.is_alphanumeric() || part == '_')
}

/// Drawing and the mouse.
impl MessageBox {
    /// Draw the box with what was typed or, while it is empty, with that hint. A locked box has no cursor.
    pub fn draw(&mut self, hint: &str, is_locked: bool, area: Rect, buffer: &mut Buffer) {
        let color = if is_locked {
            theme::LOCKED_BORDER
        } else if is_command(&self.text()) {
            theme::ACCENT
        } else {
            theme::CRIMSON
        };
        let border = Block::bordered().border_type(BorderType::Rounded).border_style(color);
        // Two free columns between the border and the text, and one row inside the border.
        let inside = border.inner(area);
        self.area = area;
        self.text_area = Rect { x: inside.x + 2, width: inside.width.saturating_sub(4), ..inside };
        border.render(area.intersection(buffer.area), buffer);
        self.keep_the_cursor_in_view();
        let pieces = if self.characters.is_empty() {
            let color = if is_locked { theme::LOCKED_TEXT } else { theme::PLACEHOLDER };
            vec![Piece::new(hint, Style::new().fg(color))]
        } else {
            self.pieces_in_view(if color == theme::ACCENT { color } else { theme::PAPER_WHITE })
        };
        Row::new(pieces).draw(self.text_area, buffer);
        if !is_locked && self.cursor_is_lit() {
            let cursor = Rect::from((self.cursor_on_the_screen(), Size::new(1, 1)));
            let lit = Style::new().fg(theme::BACKGROUND).bg(theme::PAPER_WHITE);
            buffer.set_style(cursor, lit);
        }
    }

    /// Return where the cursor is on the screen.
    pub fn cursor_on_the_screen(&self) -> Position {
        let column = self.column_of(self.cursor) - self.first_column;
        Position::new(self.text_area.x + column as u16, self.text_area.y)
    }

    /// Move the cursor to the character under the mouse, taking the end of the selection with it when it is dragged.
    pub fn point_at(&mut self, mouse: Position, is_dragging: bool) {
        let column = self.first_column + usize::from(mouse.x.saturating_sub(self.text_area.x));
        let mut end = 0;
        let under_the_mouse = self.characters.iter().position(|character| {
            end += character.width();
            column < end
        });
        self.move_to(under_the_mouse.unwrap_or(self.characters.len()), is_dragging);
    }

    /// Move the first column in view only as much as it takes for the cursor to be in the box.
    fn keep_the_cursor_in_view(&mut self) {
        let width = usize::from(self.text_area.width).max(1);
        let cursor = self.column_of(self.cursor);
        self.first_column = self.first_column.clamp((cursor + 1).saturating_sub(width), cursor);
    }

    /// Return the column where that character starts, counted from the start of the text.
    fn column_of(&self, position: usize) -> usize {
        self.characters[..position].concat().width()
    }

    /// Return the text from the first column in view on, what is selected in its color, and the suggestion after it.
    fn pieces_in_view(&self, color: Color) -> Vec<Piece> {
        let selected = self.selected();
        let mut pieces = Vec::new();
        for (position, character) in self.characters.iter().enumerate() {
            if self.column_of(position) < self.first_column {
                continue;
            }
            let mut style = Style::new().fg(color);
            if selected.contains(&position) {
                style = style.bg(theme::BOX_SELECTION);
            }
            pieces.push(Piece::new(character, style));
        }
        if let Some(suggestion) = self.suggestion() {
            pieces.push(Piece::new(&suggestion, Style::new().fg(theme::PLACEHOLDER)));
        }
        pieces
    }

    /// Tell whether the cursor shows now: it blinks, half a second on and half a second off.
    fn cursor_is_lit(&self) -> bool {
        self.last_used.elapsed().as_millis() % 1_000 < 500
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return a box with that text, where | is the cursor and [ the other end of the selection.
    fn message_box(marked: &str) -> MessageBox {
        let mut message_box = MessageBox::new();
        message_box.set_text(&marked.replace(['|', '['], ""));
        let place_of = |mark: char, other_mark: char| {
            let with_one_mark = marked.replace(other_mark, "");
            with_one_mark.chars().position(|character| character == mark)
        };
        message_box.cursor = place_of('|', '[').unwrap();
        message_box.selection_start = place_of('[', '|').unwrap_or(message_box.cursor);
        message_box
    }

    /// Return the text with the same marks.
    fn marked(message_box: &MessageBox) -> String {
        let mut characters = message_box.characters.clone();
        let (cursor, start) = (message_box.cursor, message_box.selection_start);
        if start == cursor {
            characters.insert(cursor, "|".to_string());
        } else if start < cursor {
            characters.insert(cursor, "|".to_string());
            characters.insert(start, "[".to_string());
        } else {
            characters.insert(start, "[".to_string());
            characters.insert(cursor, "|".to_string());
        }
        characters.concat()
    }

    /// Each key moves the cursor, selects or deletes as it does in the line of a shell.
    #[test]
    fn keys_edit_the_line() {
        let none = KeyModifiers::NONE;
        let (shift, control, alt) = (KeyModifiers::SHIFT, KeyModifiers::CONTROL, KeyModifiers::ALT);
        for (before, code, modifiers, after) in [
            ("ab|", KeyCode::Char('é'), none, "abé|"),
            ("[ab|", KeyCode::Char('C'), shift, "C|"),
            ("ab|", KeyCode::Left, none, "a|b"),
            ("|ab", KeyCode::Left, none, "|ab"),
            ("a[bc|d", KeyCode::Left, none, "a|bcd"),
            ("a[bc|d", KeyCode::Right, none, "abc|d"),
            ("ab|", KeyCode::Right, none, "ab|"),
            ("ab|c", KeyCode::Left, shift, "a|b[c"),
            ("ab|c", KeyCode::End, shift, "ab[c|"),
            ("ab|c", KeyCode::Home, none, "|abc"),
            ("one two.three|", KeyCode::Left, control, "one two.|three"),
            ("one two|", KeyCode::Char('b'), alt, "one |two"),
            ("|one two", KeyCode::Right, control, "one |two"),
            ("one |two", KeyCode::Right, control | shift, "one [two|"),
            ("ab|", KeyCode::Backspace, none, "a|"),
            ("|ab", KeyCode::Backspace, none, "|ab"),
            ("one two|", KeyCode::Backspace, alt, "one |"),
            ("ab|c", KeyCode::Delete, none, "ab|"),
            ("abc|", KeyCode::Delete, none, "abc|"),
            ("a[bc|d", KeyCode::Delete, none, "a|d"),
            ("one two|", KeyCode::Char('w'), control, "one |"),
            ("one| two", KeyCode::Char('u'), control, "| two"),
            ("one| two", KeyCode::Char('k'), control, "one|"),
            ("one| two", KeyCode::Char('a'), control, "|one two"),
            ("one| two", KeyCode::Char('e'), control, "one two|"),
            ("one| two", KeyCode::Char('A'), control | shift, "[one two|"),
            ("ab|", KeyCode::Char('g'), control, "ab|"),
        ] {
            let mut message_box = message_box(before);
            message_box.press(KeyEvent::new(code, modifiers));
            assert_eq!(marked(&message_box), after, "{before} {code:?} {modifiers:?}");
        }
    }

    /// The first command that starts with what was typed is suggested, and the right arrow takes it.
    #[test]
    fn command_is_completed_by_the_right_arrow() {
        let mut message_box = message_box("/m|");
        message_box.completions = vec!["/think".to_string(), "/model".to_string(), "/model 1".to_string()];
        assert_eq!(message_box.suggestion().unwrap(), "odel");
        message_box.press(KeyEvent::from(KeyCode::Right));
        assert_eq!(marked(&message_box), "/model|");
        assert_eq!(message_box.suggestion().unwrap(), " 1");
        message_box.press(KeyEvent::from(KeyCode::Left));
        assert_eq!(message_box.suggestion(), None);
    }

    /// A text longer than the box moves to keep the cursor in view, and the mouse finds the character under it.
    #[test]
    fn long_text_moves_with_the_cursor() {
        let mut message_box = message_box("0123456789日|");
        let mut buffer = Buffer::empty(Rect::new(0, 0, 14, 3));
        let mut draw = |message_box: &mut MessageBox| {
            message_box.draw("", false, buffer.area, &mut buffer);
            (3..11).map(|column| buffer[(column, 1)].symbol()).collect::<String>()
        };
        assert_eq!(draw(&mut message_box), "56789日  ");
        assert_eq!(message_box.cursor_on_the_screen(), Position::new(10, 1));
        message_box.point_at(Position::new(4, 1), false);
        assert_eq!(marked(&message_box), "012345|6789日");
        message_box.point_at(Position::new(13, 1), true);
        assert_eq!(marked(&message_box), "012345[6789日|");
        message_box.press(KeyEvent::from(KeyCode::Home));
        assert_eq!(draw(&mut message_box), "01234567");
    }
}
