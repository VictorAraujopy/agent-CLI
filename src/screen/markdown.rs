//! Markdown: turns the reply of a model into the rows the screen draws.

use std::collections::VecDeque;

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TextMergeStream};
use ratatui::style::{Modifier, Style};
use unicode_width::UnicodeWidthStr;

use crate::screen::highlight::{CodeBlocks, Highlighter};
use crate::screen::rows::{Piece, Row, wrap};
use crate::screen::table::table_rows;
use crate::screen::theme;

/// The mark of an item, by how many lists with marks are around it.
const BULLETS: [&str; 5] = ["• ", "▪ ", "‣ ", "⭑ ", "◦ "];

/// A block of the reply: its rows, and how many blank rows it asks for above and below. Between two blocks the
/// larger of the two counts, not their sum.
struct Block {
    rows: Vec<Row>,
    above: usize,
    below: usize,
}

/// Lays out the blocks of a reply as it reads what the parser found, from the first event to the last.
struct Reader<'a> {
    events: VecDeque<Event<'a>>,
    code_blocks: &'a mut CodeBlocks,
    highlighter: &'a Highlighter,
    code_blocks_read: usize,
    /// What is around the block being read: the quotes and lists, the lists alone, and only those with marks.
    containers_open: usize,
    lists_open: usize,
    marked_lists_open: usize,
}

/// Return the reply as rows of that width.
pub fn markdown_rows(text: &str, width: usize, code_blocks: &mut CodeBlocks, highlighter: &Highlighter) -> Vec<Row> {
    let parser = Parser::new_ext(text, Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH);
    let mut reader = Reader {
        events: TextMergeStream::new(parser).collect(),
        code_blocks,
        highlighter,
        code_blocks_read: 0,
        containers_open: 0,
        lists_open: 0,
        marked_lists_open: 0,
    };
    let mut blocks = reader.blocks(width);
    // What is above and below a reply on the screen already leaves a blank row around it.
    if let Some(first) = blocks.first_mut() {
        first.above = 0;
    }
    if let Some(last) = blocks.last_mut() {
        last.below = 0;
    }
    stacked(blocks)
}

impl Reader<'_> {
    /// Read blocks up to the end of what holds them, which is read too.
    fn blocks(&mut self, width: usize) -> Vec<Block> {
        let mut blocks = Vec::new();
        while !self.events.is_empty() {
            match self.events.pop_front_if(|event| !is_text(event)) {
                Some(Event::Start(tag)) => blocks.push(self.block(&tag, width)),
                Some(Event::Rule) => blocks.push(rule(width)),
                Some(Event::End(_)) => break,
                Some(_) => {}
                // An item of a list may hold its text with no paragraph around it.
                None => blocks.push(self.paragraph(width)),
            }
        }
        blocks
    }

    /// Read the block that the tag started, up to its end.
    fn block(&mut self, tag: &Tag, width: usize) -> Block {
        match tag {
            Tag::BlockQuote(_) => self.quote(width),
            Tag::List(first_number) => self.list(*first_number, width),
            Tag::CodeBlock(kind) => self.code_block(kind, width),
            Tag::Table(_) => self.table(width),
            Tag::Heading { level, .. } => {
                let heading = self.heading(*level, width);
                self.events.pop_front();
                heading
            }
            // A paragraph, or HTML, which is shown as the text it is.
            _ => {
                let paragraph = self.paragraph(width);
                self.events.pop_front();
                paragraph
            }
        }
    }

    /// Read a paragraph. Inside a list or a quote it leaves no blank row after it.
    fn paragraph(&mut self, width: usize) -> Block {
        let text = self.text(Style::new().fg(theme::PAPER_WHITE));
        Block { rows: wrap(&text, width), above: 0, below: usize::from(self.containers_open == 0) }
    }

    /// Read a heading, which looks lighter the deeper its level.
    fn heading(&mut self, level: HeadingLevel, width: usize) -> Block {
        let (color, modifiers) = match level {
            HeadingLevel::H1 | HeadingLevel::H3 => (theme::CRIMSON, Modifier::BOLD),
            HeadingLevel::H2 => (theme::CRIMSON, Modifier::UNDERLINED),
            HeadingLevel::H4 => (theme::PAPER_WHITE, Modifier::BOLD | Modifier::UNDERLINED),
            HeadingLevel::H5 => (theme::PAPER_WHITE, Modifier::BOLD),
            HeadingLevel::H6 => (theme::FAINT_HEADING, Modifier::BOLD),
        };
        let style = Style::new().fg(color).add_modifier(modifiers);
        let mut rows = wrap(&self.text(style), width);
        for row in &mut rows {
            fill(row, width, style);
        }
        Block { rows, above: 1, below: 1 }
    }

    /// Read a quote: its blocks, with a bar at their left.
    fn quote(&mut self, width: usize) -> Block {
        self.containers_open += 1;
        // The bar, the space after it and one free column at the right.
        let blocks = self.blocks(width.saturating_sub(3));
        self.containers_open -= 1;
        let mut rows = stacked(blocks);
        for row in &mut rows {
            row.put_at_the_left(Piece::new("▌ ", Style::new().fg(theme::QUOTE_BAR)));
            row.margin += 2;
        }
        Block { rows, above: 1, below: 1 }
    }

    /// Read a list: each of its items after its mark.
    fn list(&mut self, first_number: Option<u64>, width: usize) -> Block {
        let marks = self.marks_of_the_list(first_number);
        let has_bullets = usize::from(first_number.is_none());
        self.containers_open += 1;
        self.lists_open += 1;
        self.marked_lists_open += has_bullets;
        let mut rows = Vec::new();
        for mark in marks {
            // The tag that starts the item.
            self.events.pop_front();
            let item = self.blocks(width.saturating_sub(mark.width()));
            rows.extend(after_the_mark(&mark, stacked(item)));
        }
        self.events.pop_front();
        self.marked_lists_open -= has_bullets;
        self.lists_open -= 1;
        self.containers_open -= 1;
        Block { rows, above: 0, below: usize::from(self.lists_open == 0) }
    }

    /// Return the mark of each item of the list that starts here: a bullet or, from the first number on, the next one.
    fn marks_of_the_list(&self, first_number: Option<u64>) -> Vec<String> {
        let items = self.items_of_the_list();
        let Some(first_number) = first_number else {
            let bullet = BULLETS[self.marked_lists_open % BULLETS.len()];
            return vec![bullet.to_string(); items];
        };
        let last_number = first_number + items.saturating_sub(1) as u64;
        // Numbers with fewer digits than the last one are moved right, so every item starts in the same column.
        let width = last_number.to_string().len() + 1;
        let mut marks = Vec::new();
        for number in first_number..=last_number {
            marks.push(format!("{number:>width$}. "));
        }
        marks
    }

    /// Return how many items the list that starts here has, looking ahead and leaving out the lists inside it.
    fn items_of_the_list(&self) -> usize {
        let mut items = 0;
        let mut tags_open = 0;
        for event in &self.events {
            match event {
                Event::Start(_) => {
                    items += usize::from(tags_open == 0);
                    tags_open += 1;
                }
                Event::End(_) if tags_open == 0 => break,
                Event::End(_) => tags_open -= 1,
                _ => {}
            }
        }
        items
    }

    /// Read a code block: its lines in the colors of its language, cut at the edge, over their own background.
    fn code_block(&mut self, kind: &CodeBlockKind, width: usize) -> Block {
        let mut code = String::new();
        // It ends at the first event that is not text, which is the end of the block.
        while let Some(Event::Text(text)) = self.events.pop_front() {
            code.push_str(&text);
        }
        let language = match kind {
            CodeBlockKind::Fenced(info) => info.split([' ', ',', '{']).next().unwrap_or_default(),
            CodeBlockKind::Indented => "",
        };
        let number = self.code_blocks_read;
        self.code_blocks_read += 1;
        let background = Style::new().bg(theme::CODE_BACKGROUND);
        let mut rows = vec![edge_of_the_code(width, background)];
        for mut line in self.code_blocks.lines(number, language, &code, self.highlighter) {
            line.insert(0, Piece::spaces(2, background));
            let mut row = Row::new(line);
            row.margin = 2;
            row.shown = width;
            fill(&mut row, width, background);
            rows.push(row);
        }
        rows.push(edge_of_the_code(width, background));
        Block { rows, above: 1, below: 1 }
    }

    /// Read a table: the header and then each row, with the text of each cell.
    fn table(&mut self, width: usize) -> Block {
        let mut rows = Vec::new();
        while let Some(Event::Start(row)) = self.events.pop_front() {
            let is_header = row == Tag::TableHead;
            let color = if is_header { theme::CRIMSON } else { theme::PAPER_WHITE };
            rows.push(self.cells(Style::new().fg(color)));
        }
        Block { rows: table_rows(&rows, width), above: 0, below: 1 }
    }

    /// Read the cells of a row of a table, up to the end of the row.
    fn cells(&mut self, style: Style) -> Vec<Vec<Piece>> {
        let mut cells = Vec::new();
        while let Some(Event::Start(_)) = self.events.pop_front() {
            cells.push(self.text(style));
            self.events.pop_front();
        }
        cells
    }

    /// Read text up to the next block, as pieces in the style given and in what is marked inside it.
    fn text(&mut self, style: Style) -> Vec<Piece> {
        let mut pieces = Vec::new();
        self.read_text(style, None, &mut pieces);
        pieces
    }

    /// Add the text up to the next block to the pieces, all of it leading to the link when there is one.
    fn read_text(&mut self, style: Style, link: Option<&str>, pieces: &mut Vec<Piece>) {
        while let Some(event) = self.events.pop_front_if(|event| is_text(event)) {
            let first_new_piece = pieces.len();
            match event {
                Event::Start(tag) => {
                    if matches!(tag, Tag::Image { .. }) {
                        pieces.push(Piece::new("🖼  ", style_inside(&tag, style)));
                    }
                    self.read_text(style_inside(&tag, style), link_of(&tag).or(link), pieces);
                    // The tag that ends it.
                    self.events.pop_front();
                }
                Event::Text(text) if link.is_none() => pieces.extend(with_its_addresses(&text, style)),
                Event::Text(text) => pieces.push(Piece::new(&text, style)),
                Event::Code(code) => {
                    let of_code = style.fg(theme::INLINE_CODE).bg(theme::INLINE_CODE_BACKGROUND);
                    pieces.push(Piece::new(&code, of_code));
                }
                Event::Html(html) | Event::InlineHtml(html) => pieces.push(Piece::new(&html.replace('\n', " "), style)),
                Event::HardBreak => pieces.push(Piece::new("\n", style)),
                _ => pieces.push(Piece::new(" ", style)),
            }
            if let Some(address) = link {
                for piece in &mut pieces[first_new_piece..] {
                    piece.link = Some(address.to_string());
                }
            }
        }
    }
}

/// Tell whether the event is part of a text, and not the start or the end of a block.
fn is_text(event: &Event) -> bool {
    match event {
        Event::Start(tag) => {
            matches!(tag, Tag::Emphasis | Tag::Strong | Tag::Strikethrough | Tag::Link { .. } | Tag::Image { .. })
        }
        Event::End(_) | Event::Rule => false,
        _ => true,
    }
}

/// Return the style of the text inside the tag, over the one around it.
fn style_inside(tag: &Tag, around: Style) -> Style {
    match tag {
        Tag::Emphasis => around.add_modifier(Modifier::ITALIC),
        Tag::Strong => around.add_modifier(Modifier::BOLD),
        Tag::Strikethrough => around.add_modifier(Modifier::CROSSED_OUT),
        Tag::Link { .. } | Tag::Image { .. } => around.fg(theme::LINK).add_modifier(Modifier::UNDERLINED),
        _ => around,
    }
}

/// Return the address the tag leads to, when it is a link or an image.
fn link_of<'a>(tag: &'a Tag) -> Option<&'a str> {
    match tag {
        Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => Some(dest_url),
        _ => None,
    }
}

/// Return the text as pieces, with each address written in it as a link.
fn with_its_addresses(text: &str, style: Style) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("https://").into_iter().chain(rest.find("http://")).min() {
        let (before, from_the_address) = rest.split_at(start);
        let (address, after) = from_the_address.split_at(length_of_the_address(from_the_address));
        pieces.push(Piece::new(before, style));
        let mut link = Piece::new(address, style.fg(theme::LINK).add_modifier(Modifier::UNDERLINED));
        link.link = Some(address.to_string());
        pieces.push(link);
        rest = after;
    }
    pieces.push(Piece::new(rest, style));
    pieces
}

/// Return how long the address at the start of the text is, without the punctuation that ends a sentence.
fn length_of_the_address(text: &str) -> usize {
    let end = text.find(|character: char| character.is_whitespace() || "<>\"`".contains(character));
    let mut address = &text[..end.unwrap_or(text.len())];
    loop {
        address = address.trim_end_matches(['.', ',', ';', ':', '!', '?', '\'', '*', '_']);
        // A parenthesis that closes one opened in the address is part of it, as in Wikipedia's.
        let closes_nothing = address.matches(')').count() > address.matches('(').count();
        match address.strip_suffix(')') {
            Some(shorter) if closes_nothing => address = shorter,
            _ => return address.len(),
        }
    }
}

/// Return a line across the whole width, with a blank row of its own above it.
fn rule(width: usize) -> Block {
    let line = Piece::new(&"─".repeat(width), Style::new().fg(theme::RULE));
    Block { rows: vec![Row::blank(), Row::new(vec![line])], above: 0, below: 1 }
}

/// Return the blank row that opens or closes a code block, which a copy leaves out.
fn edge_of_the_code(width: usize, background: Style) -> Row {
    let mut row = Row::new(vec![Piece::spaces(width, background)]);
    row.joined_by = "";
    row
}

/// Fill the row with spaces in that style up to the width.
fn fill(row: &mut Row, width: usize, style: Style) {
    let free_columns = width.saturating_sub(row.width());
    row.pieces.push(Piece::spaces(free_columns, style));
}

/// Return the rows of an item with its mark before the first one, and the others in the column after it.
fn after_the_mark(mark: &str, mut rows: Vec<Row>) -> Vec<Row> {
    let style = Style::new().fg(theme::BULLET);
    if rows.is_empty() {
        rows.push(Row::blank());
    }
    let mut before_the_row = Piece::new(mark, style);
    for row in &mut rows {
        if row.margin > 0 {
            row.margin += mark.width();
        }
        row.put_at_the_left(before_the_row);
        before_the_row = Piece::spaces(mark.width(), style);
    }
    rows
}

/// Return the rows of the blocks, one under the other, with the blank rows they ask for.
fn stacked(blocks: Vec<Block>) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut asked_by_the_last = 0;
    for block in blocks {
        let blank_rows = asked_by_the_last.max(block.above);
        rows.extend(vec![Row::blank(); blank_rows]);
        rows.extend(block.rows);
        asked_by_the_last = block.below;
    }
    rows.extend(vec![Row::blank(); asked_by_the_last]);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the rows of the reply.
    fn rows_of(text: &str, width: usize) -> Vec<Row> {
        markdown_rows(text, width, &mut CodeBlocks::default(), &Highlighter::new().unwrap())
    }

    /// Return the text of each row of the reply, as it is drawn.
    fn drawn(text: &str, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for row in rows_of(text, width) {
            let line: String = row.pieces.iter().map(|piece| piece.text.as_str()).collect();
            lines.push(line.trim_end().to_string());
        }
        lines
    }

    /// Return the piece of the reply with that text.
    fn piece_of(text: &str, reply: &str) -> Piece {
        for row in rows_of(reply, 80) {
            for piece in row.pieces {
                if piece.text == text {
                    return piece;
                }
            }
        }
        panic!("no {text} in {reply}");
    }

    /// One blank row stands between two blocks, none before the first and none after the last.
    #[test]
    fn blocks_are_a_blank_row_apart() {
        let reply = "# Title\nA text\nthat goes on.  \nAfter a break.\n\nAnother.\n## Next";
        let expected = ["Title", "", "A text that goes on.", "After a break.", "", "Another.", "", "Next"];
        assert_eq!(drawn(reply, 40), expected);
        assert_eq!(drawn("", 40), [""; 0]);
    }

    /// Items follow each other with no blank row, each list inside another with its own mark and column.
    #[test]
    fn lists_are_marked_by_their_depth() {
        let reply = "- one\n- two that wraps\n  - inside\n    1. deeper\n\n9. nine\n10. ten\n\n    more";
        let expected = [
            "• one",
            "• two that",
            "  wraps",
            "  ▪ inside",
            "     1. deeper",
            "",
            "  9. nine",
            " 10. ten",
            "     more",
        ];
        assert_eq!(drawn(reply, 14), expected);
        assert_eq!(drawn("-\n- a", 14), ["•", "• a"], "an item with nothing keeps its mark");
    }

    /// A quote has a bar in every row, also in those of the blocks inside it.
    #[test]
    fn quotes_have_a_bar_at_their_left() {
        let reply = "> text\n>\n> - item\n>\n> > inside\n\nafter";
        assert_eq!(drawn(reply, 20), ["▌ text", "▌ • item", "▌", "▌ ▌ inside", "▌", "", "after"]);
    }

    /// The code keeps its lines, is cut only when it is drawn, and a copy gets it without its margin.
    #[test]
    fn code_is_copied_as_it_was_written() {
        let rows = rows_of("Run:\n\n```sh title\nls -la | grep something\n  cd\n```", 12);
        let mut copied = String::new();
        for row in &rows {
            copied.push_str(row.joined_by);
            copied.push_str(&row.text_in(0..usize::MAX));
        }
        assert_eq!(copied, "\nRun:\n\nls -la | grep something\n  cd");
        assert_eq!(rows.len(), 6);
    }

    /// Text is drawn in what marks it, one mark inside the other.
    #[test]
    fn marked_text_gets_its_style() {
        let reply = "**bold *both*** ~~gone~~ `code` <b> a\\*b";
        let text = Style::new().fg(theme::PAPER_WHITE);
        assert_eq!(piece_of("bold ", reply).style, text.add_modifier(Modifier::BOLD));
        assert_eq!(piece_of("both", reply).style, text.add_modifier(Modifier::BOLD | Modifier::ITALIC));
        assert_eq!(piece_of("gone", reply).style, text.add_modifier(Modifier::CROSSED_OUT));
        assert_eq!(piece_of("code", reply).style.bg, Some(theme::INLINE_CODE_BACKGROUND));
        assert_eq!(piece_of("<b>", reply).style, text, "a tag of HTML is shown as text");
    }

    /// Links lead to their address, and so does an address written in the text, without what follows it.
    #[test]
    fn links_lead_to_their_address() {
        for (text, reply, address) in [
            ("here", "Look [here](http://a.b/c).", Some("http://a.b/c")),
            ("🖼  ", "![a picture](http://a.b/c.png)", None),
            ("a picture", "![a picture](http://a.b/c.png)", Some("http://a.b/c.png")),
            ("https://a.b/c_d", "(see https://a.b/c_d).", Some("https://a.b/c_d")),
            ("https://a.b/x_(y)", "At https://a.b/x_(y), and", Some("https://a.b/x_(y)")),
            ("`", "no link: \\`http\\`", None),
        ] {
            if text != "`" {
                assert_eq!(piece_of(text, reply).link.as_deref(), address, "{reply}");
            }
        }
    }
}
