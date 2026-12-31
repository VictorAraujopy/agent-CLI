//! Rows of text: splits styled text into the rows that fit a width, draws them, and joins them again for a copy.

use std::ops::Range;
use std::ptr;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Style;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// A stretch of text in one style, which may be a link.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    pub style: Style,
    pub link: Option<String>,
}

/// One row of the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub pieces: Vec<Piece>,
    /// How many columns at the left only place the text, so a copy leaves them out.
    pub margin: usize,
    /// How many columns of the row are drawn; a copy takes the others too.
    pub shown: usize,
    /// What a copy puts between the row above and this one: a line break or, where a line was split, what was there.
    pub joined_by: &'static str,
}

/// One character as the user sees it, which may take two columns, and the piece it comes from.
struct Symbol<'a> {
    text: &'a str,
    width: usize,
    piece: &'a Piece,
}

impl Piece {
    /// Return the text in that style, as no link.
    pub fn new(text: &str, style: Style) -> Piece {
        Piece { text: text.to_string(), style, link: None }
    }

    /// Return that many spaces, for what comes after them to line up.
    pub fn spaces(columns: usize, style: Style) -> Piece {
        Piece::new(&" ".repeat(columns), style)
    }
}

impl Row {
    /// Return a row of its own line of text.
    pub fn new(pieces: Vec<Piece>) -> Row {
        Row { pieces, margin: 0, shown: usize::MAX, joined_by: "\n" }
    }

    /// Return a row with nothing in it.
    pub fn blank() -> Row {
        Row::new(Vec::new())
    }

    /// Return how many columns the row takes on the screen.
    pub fn width(&self) -> usize {
        width_of(&self.pieces).min(self.shown)
    }

    /// Put the piece at the left of the row, which moves to the right.
    pub fn put_at_the_left(&mut self, piece: Piece) {
        self.shown = self.shown.saturating_add(piece.text.width());
        self.pieces.insert(0, piece);
    }

    /// Return the row moved to the right by that many columns, which a copy leaves out.
    pub fn moved_right(mut self, columns: usize) -> Row {
        self.put_at_the_left(Piece::spaces(columns, Style::new()));
        self.margin += columns;
        self
    }

    /// Draw the row in the first line of the area, cut at its right edge.
    pub fn draw(&self, area: Rect, buffer: &mut Buffer) {
        // A terminal can be smaller than what the screen has to show, and nothing is drawn outside of it.
        let area = area.intersection(buffer.area);
        if area.is_empty() {
            return;
        }
        let mut column = area.x;
        let mut room = self.shown.min(usize::from(area.width));
        for piece in &self.pieces {
            let (end, _) = buffer.set_stringn(column, area.y, &piece.text, room, piece.style);
            room -= usize::from(end - column);
            column = end;
        }
    }

    /// Return the text in those columns, without the margin and without the spaces that end the row.
    pub fn text_in(&self, columns: Range<usize>) -> String {
        let mut text = String::new();
        let mut column = 0;
        for symbol in symbols_of(&self.pieces) {
            if column >= self.margin && columns.contains(&column) {
                text.push_str(symbol.text);
            }
            column += symbol.width;
        }
        text.trim_end().to_string()
    }

    /// Return the address of the link in that column, if there is one.
    pub fn link_at(&self, column: usize) -> Option<&str> {
        let mut end = 0;
        for piece in &self.pieces {
            end += piece.text.width();
            if column < end {
                return piece.link.as_deref();
            }
        }
        None
    }
}

impl Symbol<'_> {
    /// Tell whether the symbol ends a line of the text.
    fn is_line_break(&self) -> bool {
        self.text.ends_with('\n')
    }

    /// Tell whether the symbol is a space between words.
    fn is_space(&self) -> bool {
        self.text.trim().is_empty()
    }
}

/// Return how many columns the pieces take.
pub fn width_of(pieces: &[Piece]) -> usize {
    let mut width = 0;
    for piece in pieces {
        width += piece.text.width();
    }
    width
}

/// Split the text into rows of at most that many columns: at its line breaks, and between words when the words fit.
pub fn wrap(text: &[Piece], width: usize) -> Vec<Row> {
    let symbols = symbols_of(text);
    let mut rows = Vec::new();
    let mut start = 0;
    let mut joined_by = "\n";
    for end in ends_of_the_rows(&symbols, width) {
        let symbols_of_the_row = &symbols[start..end];
        rows.push(Row { joined_by, ..Row::new(pieces_of(symbols_of_the_row)) });
        joined_by = match symbols_of_the_row.last() {
            Some(last) if last.is_line_break() => "\n",
            Some(last) if last.is_space() => " ",
            _ => "",
        };
        start = end;
    }
    rows
}

/// Return the text as rows in one style.
pub fn text_rows(text: &str, style: Style, width: usize) -> Vec<Row> {
    wrap(&[Piece::new(text, style)], width)
}

/// Return the symbols of the text, with each tab as the spaces up to the next column that is a multiple of eight.
fn symbols_of(text: &[Piece]) -> Vec<Symbol<'_>> {
    let mut symbols = Vec::new();
    let mut column = 0;
    for piece in text {
        for symbol in piece.text.graphemes(true) {
            let (text, width) = match symbol {
                "\n" | "\r\n" => ("\n", 0),
                "\t" => ("        ".split_at(column % 8).1, 8 - column % 8),
                // Any other control character would act on the terminal instead of being shown.
                _ if symbol.contains(char::is_control) => continue,
                _ => (symbol, symbol.width()),
            };
            column = if text == "\n" { 0 } else { column + width };
            symbols.push(Symbol { text, width, piece });
        }
    }
    symbols
}

/// Return where each row ends: after a line break, before the first word that does not fit or, when a word is
/// longer than a whole row, in the middle of it.
fn ends_of_the_rows(symbols: &[Symbol], width: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut row_start = 0;
    let mut word_start = 0;
    let mut line_has_a_word = false;
    let mut column = 0;
    for (index, symbol) in symbols.iter().enumerate() {
        let does_not_fit = column + symbol.width > width && index > row_start;
        if symbol.is_line_break() {
            ends.push(index + 1);
            (row_start, word_start, column) = (index + 1, index + 1, 0);
            line_has_a_word = false;
        } else if symbol.is_space() {
            // A space that does not fit ends its row unseen. The spaces that open a line stay with its first word.
            if line_has_a_word {
                word_start = index + 1;
            }
        } else {
            line_has_a_word = true;
            if does_not_fit {
                row_start = if word_start > row_start { word_start } else { index };
                ends.push(row_start);
                column = symbols[row_start..index].iter().map(|symbol| symbol.width).sum();
            }
        }
        column += symbol.width;
    }
    ends.push(symbols.len());
    ends
}

/// Join the symbols of a row back into pieces, without the spaces and the line break that end it.
fn pieces_of(symbols: &[Symbol]) -> Vec<Piece> {
    let mut end = symbols.len();
    while end > 0 && symbols[end - 1].is_space() {
        end -= 1;
    }
    let mut pieces: Vec<Piece> = Vec::new();
    let mut last_source: Option<&Piece> = None;
    for symbol in &symbols[..end] {
        let continues_the_last = last_source.is_some_and(|source| ptr::eq(source, symbol.piece));
        match pieces.last_mut() {
            Some(piece) if continues_the_last => piece.text.push_str(symbol.text),
            _ => pieces.push(Piece { text: symbol.text.to_string(), ..symbol.piece.clone() }),
        }
        last_source = Some(symbol.piece);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the text of each row and what joins it to the one above.
    fn wrapped(text: &str, width: usize) -> Vec<(String, &'static str)> {
        let mut rows = Vec::new();
        for row in text_rows(text, Style::new(), width) {
            rows.push((row.text_in(0..usize::MAX), row.joined_by));
        }
        rows
    }

    /// Return the rows expected, in the shape wrapped gives.
    fn expected(rows: &[(&str, &'static str)]) -> Vec<(String, &'static str)> {
        rows.iter().map(|(text, joined_by)| (text.to_string(), *joined_by)).collect()
    }

    /// A line is split between words, and what the split took away is known.
    #[test]
    fn text_is_split_between_words() {
        assert_eq!(wrapped("one two three", 8), expected(&[("one two", "\n"), ("three", " ")]));
        assert_eq!(wrapped("one two  three", 7), expected(&[("one two", "\n"), ("three", " ")]));
        assert_eq!(wrapped("a\n\nb\n", 8), expected(&[("a", "\n"), ("", "\n"), ("b", "\n"), ("", "\n")]));
        assert_eq!(wrapped("", 8), expected(&[("", "\n")]));
    }

    /// A word longer than a row starts on a row of its own and is split at the edge.
    #[test]
    fn long_word_is_split_at_the_edge() {
        assert_eq!(wrapped("ab cdefghij k", 4), expected(&[("ab", "\n"), ("cdef", " "), ("ghij", ""), ("k", " ")]));
        assert_eq!(wrapped("日本語", 4), expected(&[("日本", "\n"), ("語", "")]));
        assert_eq!(wrapped("日本", 1), expected(&[("日", "\n"), ("本", "")]));
        assert_eq!(wrapped("a\n  bcdef", 4), expected(&[("a", "\n"), ("  bc", "\n"), ("def", "")]));
    }

    /// A tab goes to the next multiple of eight, and a character that would act on the terminal is left out.
    #[test]
    fn tabs_are_spaces_and_control_characters_are_left_out() {
        assert_eq!(wrapped("a\tb", 20), expected(&[("a       b", "\n")]));
        assert_eq!(wrapped("a\x1b[31mb\x07", 20), expected(&[("a[31mb", "\n")]));
    }

    /// Each piece keeps its style and its link on every row it reaches, and a copy leaves the margin out.
    #[test]
    fn pieces_keep_their_links_and_margins_are_not_copied() {
        let mut link = Piece::new("a link", Style::new());
        link.link = Some("http://a.b".to_string());
        let rows = wrap(&[Piece::new("see ", Style::new()), link], 6);
        assert_eq!((rows[0].link_at(3), rows[0].link_at(4)), (None, Some("http://a.b")));
        assert_eq!((rows[1].link_at(0), rows[1].link_at(9)), (Some("http://a.b"), None));
        let moved = rows[0].clone().moved_right(2);
        assert_eq!((moved.text_in(0..99), moved.text_in(3..5), moved.width()), ("see a".into(), "ee".into(), 7));
    }
}
