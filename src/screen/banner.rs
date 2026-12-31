//! The banner: the box that opens the conversation, with the butterfly, the name and the facts of the session.

use std::path::Path;
use std::time::Duration;

use ratatui::style::{Modifier, Style};

use crate::screen::butterfly::butterfly_rows;
use crate::screen::rows::{Piece, Row, text_rows, wrap};
use crate::screen::theme;

/// What the banner tells about the session.
pub struct Banner {
    /// None until the model is loaded.
    pub model_name: String,
    pub context_tokens: Option<u64>,
    folder: String,
}

impl Banner {
    /// Return the banner of a session with no model yet, which runs in that folder.
    pub fn new(modelo: String, folder: &Path, home: &Path) -> Banner {
        Banner { model_name: modelo, context_tokens: None, folder: with_the_home_shortened(folder, home) }
    }

    /// Return the banner as rows of that width, as it is that long after the screen opened.
    pub fn rows(&self, width: usize, time_open: Duration) -> Vec<Row> {
        let butterfly = butterfly_rows(time_open);
        // Inside the border there are two free columns on each side.
        let room = width.saturating_sub(6);
        let space_of_the_butterfly = butterfly[0].width() + 3;
        // From this width on, the longest line of the text fits beside the butterfly.
        let rows = if width >= 76 {
            side_by_side(butterfly, self.text(room - space_of_the_butterfly), space_of_the_butterfly)
        } else {
            [butterfly, vec![Row::blank()], self.text(room)].concat()
        };
        in_a_box(rows, width)
    }

    /// Return the name, what the program is, and the facts of the session.
    fn text(&self, width: usize) -> Vec<Row> {
        let name = Style::new().fg(theme::PAPER_WHITE).add_modifier(Modifier::BOLD);
        let tagline = Style::new().fg(theme::HINT);
        let model = if self.model_name.is_empty() { "none loaded".to_string() } else { self.model_name.clone() };
        let context = match self.context_tokens {
            Some(tokens) => format!("{tokens} tokens"),
            None => "not sized yet".to_string(),
        };
        [
            text_rows("agent-CLI", name, width),
            text_rows("terminal agent for local GGUF models", tagline, width),
            vec![Row::blank()],
            fact("model", &model, width),
            fact("context", &context, width),
            fact("directory", &self.folder, width),
        ]
        .concat()
    }
}

/// Return the folder with the home folder written as ~, when it is inside it.
fn with_the_home_shortened(folder: &Path, home: &Path) -> String {
    match folder.strip_prefix(home) {
        Ok(inside_the_home) => Path::new("~").join(inside_the_home).display().to_string(),
        Err(_) => folder.display().to_string(),
    }
}

/// Return a fact of the session: a faint label, and its value in the same column as the others.
fn fact(label: &str, value: &str, width: usize) -> Vec<Row> {
    let label = Piece::new(&format!("{label:<10} "), Style::new().fg(theme::LABEL));
    let value = Piece::new(value, Style::new().fg(theme::PAPER_WHITE));
    wrap(&[label, value], width)
}

/// Return the text beside the drawing, from that column on and in the middle of its height.
fn side_by_side(mut drawing: Vec<Row>, text: Vec<Row>, column_of_the_text: usize) -> Vec<Row> {
    let first_row = drawing.len().saturating_sub(text.len()) / 2;
    while drawing.len() < text.len() {
        drawing.push(Row::blank());
    }
    for (row, text) in drawing[first_row..].iter_mut().zip(text) {
        let free_columns = column_of_the_text - row.width();
        row.pieces.push(Piece::spaces(free_columns, Style::new()));
        row.pieces.extend(text.pieces);
    }
    drawing
}

/// Return the rows inside a box of that width, with a free row above and below them.
fn in_a_box(rows: Vec<Row>, width: usize) -> Vec<Row> {
    let style = Style::new().fg(theme::CRIMSON);
    let room = width.saturating_sub(6);
    let side = "─".repeat(width.saturating_sub(2));
    let mut boxed = vec![Row::new(vec![Piece::new(&format!("╭{side}╮"), style)])];
    for row in [vec![Row::blank()], rows, vec![Row::blank()]].concat() {
        let free_columns = room.saturating_sub(row.width());
        let mut pieces = vec![Piece::new("│  ", style)];
        pieces.extend(row.pieces);
        pieces.push(Piece::spaces(free_columns, style));
        pieces.push(Piece::new("  │", style));
        boxed.push(Row::new(pieces));
    }
    boxed.push(Row::new(vec![Piece::new(&format!("╰{side}╯"), style)]));
    boxed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the banner of a session in a folder of the home, as text.
    fn drawn(banner: &Banner, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for row in banner.rows(width, Duration::ZERO) {
            assert!(row.width() == width, "every row reaches the right border");
            lines.push(row.text_in(0..usize::MAX));
        }
        lines
    }

    /// The facts are beside the butterfly, with the name of the model before it is loaded.
    #[test]
    fn facts_are_beside_the_butterfly() {
        let mut banner = Banner::new("a-model".to_string(), Path::new("/home/me/projects"), Path::new("/home/me"));
        let lines = drawn(&banner, 80);
        assert_eq!(lines.len(), 14);
        assert!(lines[4].contains("  agent-CLI  "));
        assert!(lines[7].contains("  model      a-model  ") && lines[8].contains("  context    not sized yet  "));
        assert!(lines[9].contains("  directory  ~/projects  "));
        banner.context_tokens = Some(4096);
        let lines = drawn(&banner, 80);
        assert!(lines[7].contains("  model      a-model  ") && lines[8].contains("  context    4096 tokens  "));
    }

    /// Where the text does not fit beside the butterfly it goes under it, and a folder out of the home is whole.
    #[test]
    fn facts_go_under_the_butterfly_when_it_is_narrow() {
        let banner = Banner::new("a-model".to_string(), Path::new("/srv/a-project"), Path::new("/home/me"));
        let lines = drawn(&banner, 56);
        assert_eq!(lines.len(), 21);
        assert!(lines[13].starts_with("│  agent-CLI  "));
        assert!(lines[18].starts_with("│  directory  /srv/a-project  "));
    }
}
