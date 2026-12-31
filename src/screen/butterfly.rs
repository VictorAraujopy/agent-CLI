//! The butterfly of the banner, which flaps its wings from time to time.

use std::time::Duration;

use ratatui::style::Style;

use crate::screen::art::{BUTTERFLY_FOLDED, BUTTERFLY_HALF, BUTTERFLY_OPEN};
use crate::screen::rows::{Piece, Row};
use crate::screen::theme;

/// Return the butterfly as it is that long after the screen opened: its wings close and open once every four seconds.
pub fn butterfly_rows(time_open: Duration) -> Vec<Row> {
    let drawing = match time_open.as_millis() % 4_000 {
        3_600..3_700 | 3_800..3_900 => BUTTERFLY_HALF,
        3_700..3_800 => BUTTERFLY_FOLDED,
        _ => BUTTERFLY_OPEN,
    };
    let mut rows = Vec::new();
    for row in drawing {
        rows.push(Row::new(colored(row)));
    }
    rows
}

/// Return a row of the drawing with the body and the antennae in one color and the wings in another.
fn colored(row: &str) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for character in row.chars() {
        let color = match character {
            '|' | '\\' | '/' => theme::PAPER_WHITE,
            _ => theme::CRIMSON,
        };
        pieces.push(Piece::new(&character.to_string(), Style::new().fg(color)));
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the second row of the butterfly at that time, where the wings start.
    fn wings_at(milliseconds: u64) -> String {
        butterfly_rows(Duration::from_millis(milliseconds))[1].text_in(0..usize::MAX)
    }

    /// The wings stay open, and once every four seconds they close and open again.
    #[test]
    fn wings_flap_every_four_seconds() {
        let open = r"{011000}     \|/     {000110}";
        let half = r"   {0110}    \|/    {0110}";
        let folded = r"     {011}   \|/   {110}";
        for (time, expected) in
            [(0, open), (3_599, open), (3_600, half), (3_700, folded), (3_800, half), (3_900, open), (7_750, folded)]
        {
            assert_eq!(wings_at(time), expected, "at {time} ms");
        }
    }
}
