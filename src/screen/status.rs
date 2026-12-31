//! The status line: how full the context of the model is, and the keys that work.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};

use crate::screen::rows::{Piece, Row};
use crate::screen::theme;

/// How much of the model's context the conversation takes.
#[derive(Clone, Copy, Default)]
pub struct ContextInUse {
    tokens: u64,
    /// The part of the context they take, where 1 is all of it.
    fraction: f64,
}

impl ContextInUse {
    /// Return the use of a context that holds that many tokens.
    pub fn new(tokens: u64, context_limit: u64) -> ContextInUse {
        ContextInUse { tokens, fraction: tokens as f64 / context_limit as f64 }
    }

    /// Return the color that tells how close the context is to full.
    fn color(&self) -> Color {
        if self.fraction >= 0.85 {
            theme::ERROR
        } else if self.fraction >= 0.60 {
            theme::WARNING
        } else {
            theme::SUCCESS
        }
    }

    /// Return the label, a bar lit up to the part in use, the percentage and the tokens.
    fn pieces(&self) -> Vec<Piece> {
        let segments = 16;
        let lit = (self.fraction.min(1.0) * segments as f64).round_ties_even() as usize;
        let percent = (self.fraction * 100.0).round_ties_even();
        let label = Style::new().fg(theme::LABEL);
        let level = Style::new().fg(self.color());
        vec![
            Piece::new("context  ", label),
            Piece::new(&"▊".repeat(lit), level),
            Piece::new(&"▊".repeat(segments - lit), Style::new().fg(theme::UNLIT)),
            Piece::new(&format!("  {percent}%  "), level),
            Piece::new(&format!("{} tokens", self.tokens), label),
        ]
    }
}

/// Draw the context at the left and the keys at the right of the last row of the area, which may be the same row.
pub fn draw_status(context: ContextInUse, keys: &str, area: Rect, buffer: &mut Buffer) {
    Row::new(context.pieces()).draw(area, buffer);
    let keys = Row::new(vec![Piece::new(keys, Style::new().fg(theme::HINT))]);
    let last_row = area.rows().next_back().unwrap_or_default();
    let free_columns = last_row.width.saturating_sub(keys.width() as u16);
    let at_the_right = Rect { x: last_row.x + free_columns, width: last_row.width - free_columns, ..last_row };
    keys.draw(at_the_right, buffer);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return how many segments are lit, the percentage and the color, for those tokens of a context of 1000.
    fn drawn(tokens: u64) -> (usize, String, Color) {
        let pieces = ContextInUse::new(tokens, 1000).pieces();
        (pieces[1].text.chars().count(), pieces[3].text.trim().to_string(), pieces[3].style.fg.unwrap())
    }

    /// The bar fills with the conversation and changes its color as the context gets close to full.
    #[test]
    fn bar_fills_and_changes_its_color() {
        assert_eq!(drawn(0), (0, "0%".to_string(), theme::SUCCESS));
        assert_eq!(drawn(599), (10, "60%".to_string(), theme::SUCCESS));
        assert_eq!(drawn(600), (10, "60%".to_string(), theme::WARNING));
        assert_eq!(drawn(850), (14, "85%".to_string(), theme::ERROR));
        assert_eq!(drawn(1200), (16, "120%".to_string(), theme::ERROR));
    }

    /// The keys share the row of the context, or go to the second row when there is one.
    #[test]
    fn keys_are_at_the_right_of_the_last_row() {
        let context = ContextInUse::new(12, 1000);
        let mut buffer = Buffer::empty(Rect::new(0, 0, 60, 1));
        draw_status(context, "ctrl+q quit", buffer.area, &mut buffer);
        let expected = "context  ▊▊▊▊▊▊▊▊▊▊▊▊▊▊▊▊  1%  12 tokens         ctrl+q quit";
        assert_eq!(buffer.content.iter().map(|cell| cell.symbol()).collect::<String>(), expected);
        let mut buffer = Buffer::empty(Rect::new(0, 0, 45, 2));
        draw_status(context, "ctrl+q quit", buffer.area, &mut buffer);
        assert_eq!(buffer[(34, 1)].symbol(), "c");
    }
}
