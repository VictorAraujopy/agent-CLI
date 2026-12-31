//! What part of a long content is in view, and the bar that shows it.

use std::ops::Range;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;

use crate::screen::theme;

/// Blocks that fill a cell from its bottom up, by how many eighths of it they fill.
const EIGHTHS: [&str; 8] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇"];

/// The rows of a content that are in view.
#[derive(Clone, Copy, Default)]
pub struct Scroll {
    /// The first row in view.
    pub top: usize,
    /// How many rows fit in view, and how many there are.
    pub height: usize,
    pub rows: usize,
}

impl Scroll {
    /// Return the first row in view when the last one is at the bottom.
    pub fn last_top(&self) -> usize {
        self.rows.saturating_sub(self.height)
    }

    /// Bring that row to the top, or as close to it as the rows below it allow.
    pub fn go_to(&mut self, row: usize) {
        self.top = row.min(self.last_top());
    }

    /// Move by that many rows, up when the number is negative.
    pub fn by(&mut self, rows: isize) {
        self.go_to(self.top.saturating_add_signed(rows));
    }

    /// Move the content only as much as it takes for those rows to be in view.
    pub fn show(&mut self, rows: Range<usize>) {
        if rows.end > self.top + self.height {
            self.top = rows.end - self.height;
        }
        if rows.start < self.top {
            self.top = rows.start;
        }
    }

    /// Return how many rows of the content each row of the bar stands for.
    pub fn rows_per_row_of_the_bar(&self) -> f64 {
        self.rows as f64 / self.height as f64
    }

    /// Return the part of the bar that stands for what is in view, in eighths of a row, or None when all of it is.
    pub fn thumb(&self) -> Option<Range<usize>> {
        if self.height == 0 || self.rows <= self.height {
            return None;
        }
        let height = self.height as f64;
        let length = (height / self.rows_per_row_of_the_bar()).max(1.0);
        let start = (height - length) * self.top as f64 / self.last_top() as f64;
        let start_in_eighths = (start * 8.0) as usize;
        Some(start_in_eighths..start_in_eighths + (length * 8.0).ceil() as usize)
    }

    /// Draw the bar in the area, which is as high as the content in view; nothing is drawn when all of it is.
    pub fn draw_bar(&self, area: Rect, buffer: &mut Buffer) {
        let Some(thumb) = self.thumb() else {
            return;
        };
        let track = Style::new().fg(theme::SCROLL_THUMB).bg(theme::SCROLL_TRACK);
        let thumb_over_the_track = Style::new().fg(theme::SCROLL_TRACK).bg(theme::SCROLL_THUMB);
        for (index, row) in area.intersection(buffer.area).rows().enumerate() {
            let (start, end) = (index * 8, index * 8 + 8);
            let (symbol, style) = if thumb.end <= start || thumb.start >= end {
                (" ", track)
            } else if thumb.start > start {
                (EIGHTHS[end - thumb.start], track)
            } else if thumb.end < end {
                (EIGHTHS[end - thumb.end], thumb_over_the_track)
            } else {
                (" ", thumb_over_the_track)
            };
            for cell in row.positions() {
                buffer[cell].set_symbol(symbol).set_style(style);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The view never goes past the first or the last row.
    #[test]
    fn view_stays_inside_the_content() {
        let mut scroll = Scroll { top: 0, height: 10, rows: 25 };
        scroll.by(-2);
        assert_eq!(scroll.top, 0);
        scroll.by(100);
        assert_eq!(scroll.top, 15);
        let mut all_in_view = Scroll { top: 0, height: 10, rows: 4 };
        all_in_view.by(3);
        assert_eq!((all_in_view.top, all_in_view.thumb()), (0, None));
    }

    /// Showing a row moves the content only when it is out of view.
    #[test]
    fn showing_a_row_moves_as_little_as_it_can() {
        let mut scroll = Scroll { top: 5, height: 10, rows: 25 };
        for (rows, top) in [(6..7, 5), (14..16, 6), (2..3, 2), (0..1, 0)] {
            scroll.show(rows);
            assert_eq!(scroll.top, top);
        }
    }

    /// The bar tells what part is in view, to the eighth of a row.
    #[test]
    fn bar_stands_for_what_is_in_view() {
        let mut scroll = Scroll { top: 0, height: 4, rows: 16 };
        assert_eq!(scroll.thumb(), Some(0..8));
        scroll.top = 5;
        assert_eq!(scroll.thumb(), Some(10..18));
        let mut buffer = Buffer::empty(Rect::new(0, 0, 1, 4));
        scroll.draw_bar(buffer.area, &mut buffer);
        let symbols: Vec<&str> = buffer.content.iter().map(|cell| cell.symbol()).collect();
        assert_eq!(symbols, [" ", "▆", "▆", " "]);
        scroll.top = 12;
        assert_eq!(scroll.thumb(), Some(24..32));
    }
}
