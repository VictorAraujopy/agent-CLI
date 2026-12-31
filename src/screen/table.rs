//! Tables: shares the width among the columns, and draws the cells with lines between them.

use ratatui::style::Style;

use crate::screen::rows::{Piece, Row, width_of, wrap};
use crate::screen::theme;

/// The text of a cell.
type Cell = Vec<Piece>;

/// Return the table as rows of that width. The first of its rows is the header.
pub fn table_rows(table: &[Vec<Cell>], width: usize) -> Vec<Row> {
    let widths = widths_of_the_columns(table, width);
    let mut rows = Vec::new();
    let mut line_above = line("┌", "┬", "┐", &widths);
    for (number, cells) in table.iter().enumerate() {
        rows.push(line_above);
        rows.extend(rows_of_the_cells(cells, &widths, number == 0));
        line_above = line("├", "┼", "┤", &widths);
    }
    rows.push(line("└", "┴", "┘", &widths));
    rows
}

/// Return how wide each column is, with one free column on each side of its text.
fn widths_of_the_columns(table: &[Vec<Cell>], width: usize) -> Vec<usize> {
    let columns = table.first().map_or(0, Vec::len);
    let mut text_widths = vec![2; columns];
    let mut longest_words = vec![2; columns];
    for cells in table {
        for (column, cell) in cells.iter().enumerate().take(columns) {
            text_widths[column] = text_widths[column].max(width_of(cell) + 2);
            longest_words[column] = longest_words[column].max(longest_word_in(cell) + 2);
        }
    }
    let lines_between = columns + 1;
    shared(text_widths, &longest_words, width.saturating_sub(lines_between))
}

/// Return the width of the longest word of the cell.
fn longest_word_in(cell: &[Piece]) -> usize {
    let text: String = cell.iter().map(|piece| piece.text.as_str()).collect();
    let mut longest = 0;
    for word in text.split_whitespace() {
        longest = longest.max(width_of(&[Piece::new(word, Style::new())]));
    }
    longest
}

/// Return the widths that together take the whole room, from the ones that each column would like.
fn shared(mut widths: Vec<usize>, minimums: &[usize], room: usize) -> Vec<usize> {
    let mut missing = widths.iter().sum::<usize>().saturating_sub(room);
    // From the first column on, each one gives what it can without splitting its longest word.
    for (width, minimum) in widths.iter_mut().zip(minimums) {
        let given = missing.min(width.saturating_sub(*minimum));
        *width -= given;
        missing -= given;
    }
    // What is left over, or is still missing, is shared in proportion to the widths.
    let taken = widths.iter().sum::<usize>().max(1);
    let mut taken_so_far = 0;
    let mut start = 0;
    let mut shared_widths = Vec::new();
    for width in widths {
        taken_so_far += width;
        let end = taken_so_far * room / taken;
        shared_widths.push(end - start);
        start = end;
    }
    shared_widths
}

/// Return a line across the table, with those marks at its ends and where it crosses the columns.
fn line(left: &str, crossing: &str, right: &str, widths: &[usize]) -> Row {
    let mut columns = Vec::new();
    for width in widths {
        columns.push("─".repeat(*width));
    }
    let text = format!("{left}{}{right}", columns.join(crossing));
    Row::new(vec![Piece::new(&text, Style::new().fg(theme::TABLE_LINE))])
}

/// Return the rows of a row of the table, as many as its tallest cell needs.
fn rows_of_the_cells(cells: &[Cell], widths: &[usize], is_header: bool) -> Vec<Row> {
    let mut wrapped_cells = Vec::new();
    let mut height = 0;
    for (cell, width) in cells.iter().zip(widths) {
        let rows = wrap(cell, width.saturating_sub(2));
        height = height.max(rows.len());
        wrapped_cells.push(rows);
    }
    let bar = Piece::new("│", Style::new().fg(theme::TABLE_LINE));
    let mut rows = Vec::new();
    for number in 0..height {
        let mut pieces = vec![bar.clone()];
        for (cell, width) in wrapped_cells.iter().zip(widths) {
            // The header stands on the line under it; any other cell starts right below the line above it.
            let blank_rows_above = if is_header { height - cell.len() } else { 0 };
            let text = number.checked_sub(blank_rows_above).and_then(|number| cell.get(number));
            pieces.extend(in_a_column(text, *width));
            pieces.push(bar.clone());
        }
        rows.push(Row::new(pieces));
    }
    rows
}

/// Return a row of a cell, or an empty one, with the spaces that make it as wide as its column.
fn in_a_column(text: Option<&Row>, width: usize) -> Vec<Piece> {
    let mut pieces = vec![Piece::spaces(1, Style::new())];
    if let Some(row) = text {
        pieces.extend(row.pieces.clone());
    }
    let free_columns = width.saturating_sub(width_of(&pieces));
    pieces.push(Piece::spaces(free_columns, Style::new()));
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return a table of plain text drawn in that width.
    fn drawn(table: &[&[&str]], width: usize) -> Vec<String> {
        let mut cells = Vec::new();
        for row in table {
            cells.push(row.iter().map(|text| vec![Piece::new(text, Style::new())]).collect());
        }
        let mut lines = Vec::new();
        for row in table_rows(&cells, width) {
            lines.push(row.text_in(0..usize::MAX));
        }
        lines
    }

    /// The columns share the whole width in proportion to what they hold.
    #[test]
    fn table_takes_the_whole_width() {
        let expected = [
            "┌────┬───────────┐",
            "│ a  │ bcdef     │",
            "├────┼───────────┤",
            "│ 1  │ 2         │",
            "└────┴───────────┘",
        ];
        assert_eq!(drawn(&[&["a", "bcdef"], &["1", "2"]], 18), expected);
        assert_eq!(shared(vec![6, 7, 13], &[1, 1, 1], 88), [20, 24, 44]);
    }

    /// When the text does not fit, the first columns wrap before the last one, and none splits a word if it can.
    #[test]
    fn cells_wrap_when_the_text_does_not_fit() {
        let expected = [
            "┌───────┬─────┐",
            "│ a     │     │",
            "│ title │ b   │",
            "├───────┼─────┤",
            "│ one   │ two │",
            "│ word  │     │",
            "└───────┴─────┘",
        ];
        assert_eq!(drawn(&[&["a title", "b"], &["one word", "two"]], 15), expected);
        assert_eq!(shared(vec![9, 9, 9, 30], &[9, 9, 9, 13], 37), [8, 8, 8, 13]);
    }
}
