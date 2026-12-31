//! The conversation on the screen: its blocks one under the other, what part of them is in view and what is selected.

use std::ops::Range;
use std::time::Duration;

use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::Style;

use crate::AppResult;
use crate::screen::banner::Banner;
use crate::screen::highlight::Highlighter;
use crate::screen::messages::{Block, ReplyOnScreen, ToolOnScreen};
use crate::screen::rows::Row;
use crate::screen::scroll::Scroll;
use crate::screen::theme;

/// The banner and the blocks of the conversation, in the area where they scroll.
pub struct ConversationView {
    pub banner: Banner,
    banner_rows: Vec<Row>,
    blocks: Vec<LaidOutBlock>,
    pub scroll: Scroll,
    /// Whether the last row stays in view while the conversation grows, until the user scrolls up.
    follows_the_end: bool,
    selection: Option<Selection>,
    highlighter: Highlighter,
    /// Where the rows were drawn last, without the column of the scroll bar, which comes right after it.
    pub area: Rect,
}

/// A block with the rows it takes, made again only when the block or the width changes.
struct LaidOutBlock {
    block: Block,
    rows: Vec<Row>,
    width_of_the_rows: Option<usize>,
}

/// A place in the text: a row, counted from the first of the banner, and a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place {
    row: usize,
    column: usize,
}

/// Where the mouse is in the scroll bar: in the part that stands for what is in view, or on one side of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PartOfTheBar {
    Above,
    Thumb,
    Below,
}

/// The text between where the button of the mouse went down and where it is now, in any order.
struct Selection {
    start: Place,
    end: Place,
}

impl ConversationView {
    /// Return the view of a conversation that has only the banner.
    pub fn new(banner: Banner) -> AppResult<ConversationView> {
        Ok(ConversationView {
            banner,
            banner_rows: Vec::new(),
            blocks: Vec::new(),
            scroll: Scroll::default(),
            follows_the_end: false,
            selection: None,
            highlighter: Highlighter::new()?,
            area: Rect::default(),
        })
    }

    /// Add a block under the others.
    pub fn add(&mut self, block: Block) {
        self.blocks.push(LaidOutBlock { block, rows: Vec::new(), width_of_the_rows: None });
    }

    /// Add a piece to the reply being written. After anything else, it starts the next reply.
    pub fn add_piece(&mut self, piece: &str) {
        if !matches!(self.last_block(), Some(Block::Reply(_))) {
            self.add(Block::Reply(ReplyOnScreen::default()));
        }
        if let Some(Block::Reply(reply)) = self.last_block() {
            reply.add(piece);
        }
    }

    /// Return the tool shown last, to change what it shows, when nothing came after it.
    pub fn last_tool(&mut self) -> Option<&mut ToolOnScreen> {
        match self.last_block() {
            Some(Block::Tool(tool)) => Some(tool),
            _ => None,
        }
    }

    /// Return how many blocks there are.
    pub fn count_of_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Take off the screen every block after that many.
    pub fn keep_only(&mut self, count_of_blocks: usize) {
        self.blocks.truncate(count_of_blocks);
        self.selection = None;
    }

    /// Bring the end of the conversation into view, and keep it there while the conversation grows.
    pub fn follow_the_end(&mut self) {
        self.follows_the_end = true;
    }

    /// Show rows from that one on. The end is followed again once it is reached.
    pub fn scroll_to(&mut self, top: usize) {
        self.scroll.go_to(top);
        self.follows_the_end = self.scroll.top == self.scroll.last_top();
    }

    /// Return the last block to be changed, which makes its rows be made again.
    fn last_block(&mut self) -> Option<&mut Block> {
        let last = self.blocks.last_mut()?;
        last.width_of_the_rows = None;
        Some(&mut last.block)
    }

    /// Return every row, in order, from the first of the banner.
    fn rows(&self) -> impl Iterator<Item = &Row> {
        let rows_of_the_blocks = self.blocks.iter().flat_map(|laid_out| &laid_out.rows);
        self.banner_rows.iter().chain(rows_of_the_blocks)
    }
}

/// Drawing.
impl ConversationView {
    /// Draw what is in view in the area, as it is that long after the screen opened, with the scroll bar at its right.
    pub fn draw(&mut self, area: Rect, time_open: Duration, buffer: &mut Buffer) {
        // The column of the bar is always kept free, so the text does not wrap again when the bar appears.
        let text_width = area.width.saturating_sub(1);
        let bar = Rect { x: area.x + text_width, width: area.width - text_width, ..area };
        if text_width != self.area.width {
            // The text wraps at other places, so what was selected is no longer where it was.
            self.selection = None;
        }
        self.area = Rect { width: text_width, ..area };
        self.lay_out(usize::from(text_width), time_open);
        self.scroll.height = usize::from(area.height);
        self.scroll.rows = self.rows().count();
        let top = if self.follows_the_end { self.scroll.rows } else { self.scroll.top };
        self.scroll.go_to(top);
        for (row, place) in self.rows().skip(self.scroll.top).zip(self.area.rows()) {
            row.draw(place, buffer);
        }
        self.draw_selection(buffer);
        self.scroll.draw_bar(bar, buffer);
    }

    /// Make the rows of what changed since they were made, or of everything when the width is another.
    fn lay_out(&mut self, width: usize, time_open: Duration) {
        self.banner_rows = self.banner.rows(width, time_open);
        for laid_out in &mut self.blocks {
            if laid_out.width_of_the_rows != Some(width) {
                laid_out.rows = laid_out.block.rows(width, &self.highlighter);
                laid_out.width_of_the_rows = Some(width);
            }
        }
    }

    /// Put the color of a selection behind the text selected.
    fn draw_selection(&self, buffer: &mut Buffer) {
        let Some(selection) = &self.selection else {
            return;
        };
        let rows_in_view = self.rows().enumerate().skip(self.scroll.top);
        for ((number, row), place) in rows_in_view.zip(self.area.intersection(buffer.area).rows()) {
            let columns = selection.columns_in(number);
            for (column, cell) in place.positions().enumerate().take(row.width()).skip(row.margin) {
                if columns.contains(&column) {
                    buffer[cell].set_style(Style::new().bg(theme::SELECTION));
                }
            }
        }
    }
}

/// The mouse.
impl ConversationView {
    /// Return the part of the scroll bar under the mouse, if the mouse is on it.
    pub fn part_of_the_bar_at(&self, mouse: Position) -> Option<PartOfTheBar> {
        let is_on_the_bar = mouse.x == self.area.right() && (self.area.top()..self.area.bottom()).contains(&mouse.y);
        if !is_on_the_bar {
            return None;
        }
        let thumb = self.scroll.thumb()?;
        let row_in_eighths = usize::from(mouse.y - self.area.y) * 8;
        if row_in_eighths + 8 <= thumb.start {
            Some(PartOfTheBar::Above)
        } else if row_in_eighths >= thumb.end {
            Some(PartOfTheBar::Below)
        } else {
            Some(PartOfTheBar::Thumb)
        }
    }

    /// Return the place of the text under the mouse; out of the area, the closest one in view.
    pub fn place_at(&self, mouse: Position) -> Place {
        let last_row = self.area.bottom().saturating_sub(1).max(self.area.y);
        let row = mouse.y.clamp(self.area.y, last_row) - self.area.y;
        Place { row: self.scroll.top + usize::from(row), column: usize::from(mouse.x.saturating_sub(self.area.x)) }
    }

    /// Return the address of the link in that place, if there is one.
    pub fn link_at(&self, place: Place) -> Option<String> {
        let row = self.rows().nth(place.row)?;
        row.link_at(place.column).map(str::to_string)
    }

    /// Select from one place to the other.
    pub fn select(&mut self, start: Place, end: Place) {
        self.selection = Some(Selection { start, end });
    }

    /// Forget what was selected.
    pub fn select_nothing(&mut self) {
        self.selection = None;
    }

    /// Return the text selected as it was written, without the breaks that only the width of the screen made.
    pub fn text_selected(&self) -> Option<String> {
        let selection = self.selection.as_ref()?;
        let mut text = String::new();
        for (number, row) in self.rows().enumerate() {
            let columns = selection.columns_in(number);
            if columns.is_empty() {
                continue;
            }
            if number > selection.first().row {
                text.push_str(row.joined_by);
            }
            text.push_str(&row.text_in(columns));
        }
        Some(text)
    }
}

impl Selection {
    /// Return the place that comes first in the text.
    fn first(&self) -> Place {
        self.start.min(self.end)
    }

    /// Return the columns selected in that row, up to the last one when the selection goes on in the next row.
    fn columns_in(&self, row: usize) -> Range<usize> {
        let first = self.first();
        let last = self.start.max(self.end);
        if row < first.row || row > last.row {
            return 0..0;
        }
        let start = if row == first.row { first.column } else { 0 };
        let end = if row == last.row { last.column + 1 } else { usize::MAX };
        start..end
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::screen::messages::Tone;

    /// Return the view of a conversation with a reply, drawn in an area of that size at the corner of the terminal.
    fn view_of(reply: &str, width: u16, height: u16) -> ConversationView {
        let mut view =
            ConversationView::new(Banner::new("a-model".to_string(), Path::new("/project"), Path::new("/home")))
                .unwrap();
        view.add_piece(reply);
        draw(&mut view, width, height);
        view
    }

    /// Draw the view and return what is in it.
    fn draw(view: &mut ConversationView, width: u16, height: u16) -> Buffer {
        let mut buffer = Buffer::empty(Rect::new(0, 0, width, height));
        view.draw(buffer.area, Duration::ZERO, &mut buffer);
        buffer
    }

    /// Return the place of the first row that has the text, at the column it starts in.
    fn place_of(view: &ConversationView, text: &str) -> Place {
        for (number, row) in view.rows().enumerate() {
            let line: String = row.pieces.iter().map(|piece| piece.text.as_str()).collect();
            if let Some(start) = line.find(text) {
                let column = line[..start].chars().count();
                return Place { row: number, column };
            }
        }
        panic!("{text} is not on the screen");
    }

    /// The first row stays in view until the end is followed; scrolling up stops that, and reaching the end resumes it.
    #[test]
    fn end_is_followed_until_the_user_scrolls_up() {
        let mut view = view_of("one\n\ntwo", 40, 10);
        assert_eq!(view.scroll.top, 0);
        view.follow_the_end();
        draw(&mut view, 40, 10);
        assert_eq!(view.scroll.top, view.scroll.last_top());
        view.scroll_to(view.scroll.top - 2);
        view.add_piece("\n\nthree");
        draw(&mut view, 40, 10);
        assert_eq!(view.scroll.top, view.scroll.last_top() - 4);
        view.scroll_to(1000);
        view.add_piece("\n\nfour");
        draw(&mut view, 40, 10);
        assert_eq!(view.scroll.top, view.scroll.last_top());
    }

    /// A piece after a tool or a notice belongs to the next reply, and a turn can be taken off the screen.
    #[test]
    fn pieces_go_to_the_reply_being_written() {
        let mut view = view_of("one ", 40, 10);
        view.add_piece("two");
        assert_eq!(view.count_of_blocks(), 1);
        view.add(Block::Notice("a notice".to_string(), Tone::Muted));
        view.add_piece("three");
        assert_eq!(view.count_of_blocks(), 3);
        assert!(view.last_tool().is_none());
        view.keep_only(1);
        draw(&mut view, 40, 10);
        assert_eq!(view.rows().last().unwrap().text_in(0..99), "one two");
    }

    /// What is copied has the line breaks the model wrote, and not the ones of the screen, whatever way it was dragged.
    #[test]
    fn selection_is_copied_as_it_was_written() {
        let text = "a text that wraps in the screen\n\n- an item";
        let mut view = view_of(text, 26, 30);
        assert_eq!(view.text_selected(), None);
        let (start, end) = (place_of(&view, "wraps"), place_of(&view, "item"));
        view.select(start, end);
        assert_eq!(view.text_selected().unwrap(), "wraps in the screen\n\n• an i");
        view.select(end, start);
        assert_eq!(view.text_selected().unwrap(), "wraps in the screen\n\n• an i");
        let buffer = draw(&mut view, 26, 30);
        let (column, row) = (start.column as u16, start.row as u16);
        assert_eq!(buffer[(column, row)].bg, theme::SELECTION);
        assert_ne!(buffer[(column - 1, row)].bg, theme::SELECTION);
    }

    /// A link is found under the mouse, also after the conversation was scrolled.
    #[test]
    fn link_is_found_under_the_mouse() {
        let mut view = view_of("a [link](http://a.b) here", 40, 10);
        view.follow_the_end();
        draw(&mut view, 40, 10);
        assert_eq!(view.link_at(view.place_at(Position::new(4, 9))).unwrap(), "http://a.b");
        assert_eq!(view.link_at(view.place_at(Position::new(9, 9))), None);
        assert_eq!(view.link_at(view.place_at(Position::new(4, 0))), None);
    }
}
