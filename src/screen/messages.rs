//! The blocks of the conversation on the screen: what the user sent, what the model thought and answered, the tools
//! it ran, and the notices of the screen itself.

use ratatui::style::{Color, Modifier, Style};

use crate::inference::model::{THINKING_CLOSES, THINKING_OPENS, thinking_and_answer};
use crate::screen::highlight::{CodeBlocks, Highlighter};
use crate::screen::markdown::markdown_rows;
use crate::screen::rows::{Piece, Row, text_rows, wrap};
use crate::screen::theme;
use crate::tools::tool::{Ending, ToolResult};
use crate::tools::toolbox::ToolUse;

/// A part of the conversation. Its rows start with a blank one, which parts it from what is above.
pub enum Block {
    UserMessage(String),
    Reply(ReplyOnScreen),
    Tool(ToolOnScreen),
    /// Something the screen itself says, in the tone it says it.
    Notice(String, Tone),
}

/// How a notice is to be taken, which gives it its color.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    Muted,
    Warning,
    Error,
}

/// A reply of the model, which grows as its pieces arrive.
#[derive(Default)]
pub struct ReplyOnScreen {
    /// Everything the model wrote, with what it thought, as it arrived.
    written: String,
    code_blocks: CodeBlocks,
}

/// A tool a reply asked for: what it acts on, what it would change, and how it ended.
pub struct ToolOnScreen {
    tool_use: ToolUse,
    /// Whether the user has to say if the tool may run.
    pub is_asking: bool,
    pub result: Option<ToolResult>,
}

impl Block {
    /// Return the block as rows of that width.
    pub fn rows(&mut self, width: usize, highlighter: &Highlighter) -> Vec<Row> {
        // The text of the user starts at the left edge, and everything else two columns after it. Both leave two
        // columns free at the right, so they wrap at the same column.
        let width = width.saturating_sub(2);
        let width_after_the_edge = width.saturating_sub(2);
        match self {
            Block::UserMessage(text) => user_rows(text, width),
            Block::Reply(reply) => moved_right(reply.rows(width_after_the_edge, highlighter)),
            Block::Tool(tool) => moved_right(tool.rows(width_after_the_edge)),
            Block::Notice(text, tone) => {
                let mut rows = vec![Row::blank()];
                rows.extend(text_rows(text, Style::new().fg(tone.color()), width_after_the_edge));
                moved_right(rows)
            }
        }
    }
}

impl Tone {
    /// Return the color of a notice in that tone.
    fn color(self) -> Color {
        match self {
            Tone::Muted => theme::HINT,
            Tone::Warning => theme::WARNING,
            Tone::Error => theme::ERROR,
        }
    }
}

impl ReplyOnScreen {
    /// Add one piece of what the model writes to the end of the reply.
    pub fn add(&mut self, piece: &str) {
        self.written.push_str(piece);
    }

    /// Return what the model thought, when it did, above what it answered.
    fn rows(&mut self, width: usize, highlighter: &Highlighter) -> Vec<Row> {
        let (thinking, answer) = thinking_and_answer_so_far(&self.written);
        let mut rows = Vec::new();
        if !thinking.is_empty() {
            rows.push(Row::blank());
            rows.extend(text_rows(thinking, Style::new().fg(theme::HINT), width));
        }
        let answer_rows = markdown_rows(answer, width, &mut self.code_blocks, highlighter);
        if !answer_rows.is_empty() {
            rows.push(Row::blank());
            rows.extend(answer_rows);
        }
        rows
    }
}

impl ToolOnScreen {
    /// Return a tool that was asked for and did not run yet.
    pub fn new(tool_use: ToolUse) -> ToolOnScreen {
        ToolOnScreen { tool_use, is_asking: false, result: None }
    }

    /// Return the name of the tool and what it acts on and, under it, the lines it changes, the question whether it
    /// may run and how it ended.
    fn rows(&self, width: usize) -> Vec<Row> {
        let plain_text = Style::new().fg(theme::PAPER_WHITE);
        let title = [
            Piece::new("● ", Style::new().fg(theme::CRIMSON)),
            Piece::new(&self.tool_use.name, plain_text.add_modifier(Modifier::BOLD)),
            Piece::new(&format!("  {}", self.tool_use.summary), plain_text),
        ];
        let mut details = Vec::new();
        let width_of_the_details = width.saturating_sub(2);
        for line in &self.tool_use.preview {
            details.extend(text_rows(line, style_of_a_change(line), width_of_the_details));
        }
        if self.is_asking {
            let question = "allow?  y yes   n no   esc stops the turn";
            details.push(Row::blank());
            details.extend(text_rows(question, Style::new().fg(theme::WARNING), width_of_the_details));
        }
        if let Some(result) = &self.result {
            details.extend(rows_of_a_result(result, width_of_the_details));
        }
        let mut rows = vec![Row::blank()];
        rows.extend(wrap(&title, width));
        rows.extend(moved_right(details));
        rows
    }
}

/// Split what the model wrote so far into thinking and answer, leaving out a tag that is still being written.
fn thinking_and_answer_so_far(written: &str) -> (&str, &str) {
    if THINKING_OPENS.starts_with(written.trim_start()) {
        return ("", "");
    }
    let (mut thinking, answer) = thinking_and_answer(written);
    if !written.contains(THINKING_CLOSES) {
        thinking = without_a_tag_half_written(thinking, THINKING_CLOSES).trim_end();
    }
    (thinking, answer)
}

/// Return the text without its end, when that end is the start of the tag.
fn without_a_tag_half_written<'a>(text: &'a str, tag: &str) -> &'a str {
    for letters_written in (1..tag.len()).rev() {
        if let Some(before_the_tag) = text.strip_suffix(&tag[..letters_written]) {
            return before_the_tag;
        }
    }
    text
}

/// Return the user's message after its mark, shown exactly as it was typed.
fn user_rows(text: &str, width: usize) -> Vec<Row> {
    let mark = Style::new().fg(theme::CRIMSON).add_modifier(Modifier::BOLD);
    let text_style = Style::new().fg(theme::PAPER_WHITE);
    let mut rows = moved_right(text_rows(text, text_style, width.saturating_sub(2)));
    rows[0].pieces[0] = Piece::new("> ", mark);
    rows.insert(0, Row::blank());
    rows
}

/// Return the color of a line of what a tool would change: + comes into the file, - leaves it, the rest is faint.
fn style_of_a_change(line: &str) -> Style {
    let color = if line.starts_with("+ ") {
        theme::SUCCESS
    } else if line.starts_with("- ") {
        theme::ERROR
    } else {
        theme::LABEL
    };
    Style::new().fg(color)
}

/// Return what a tool gave, in the color of how it ended: the first line after a mark, the others under it.
fn rows_of_a_result(result: &ToolResult, width: usize) -> Vec<Row> {
    let color = match result.ending {
        Ending::Failed => theme::ERROR,
        Ending::Denied => theme::WARNING,
        Ending::Done | Ending::NotRun => theme::HINT,
    };
    let text = format!("⎿ {}", result.summary.trim_end().replace('\n', "\n  "));
    text_rows(&text, Style::new().fg(color), width)
}

/// Return the rows moved two columns to the right.
fn moved_right(rows: Vec<Row>) -> Vec<Row> {
    let mut moved = Vec::new();
    for row in rows {
        moved.push(row.moved_right(2));
    }
    moved
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::tools::toolbox::Toolbox;

    /// Return the block as text, without what a copy leaves out.
    fn drawn(mut block: Block, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        for row in block.rows(width, &Highlighter::new().unwrap()) {
            lines.push(row.pieces.iter().map(|piece| piece.text.as_str()).collect::<String>().trim_end().to_string());
        }
        lines
    }

    /// Return a reply that arrived in those pieces.
    fn reply(pieces: &[&str]) -> Block {
        let mut reply = ReplyOnScreen::default();
        for piece in pieces {
            reply.add(piece);
        }
        Block::Reply(reply)
    }

    /// Thinking is what comes between the tags at the start; a tag still being written belongs to neither part.
    #[test]
    fn what_was_written_is_split_into_thinking_and_answer() {
        for (written, thinking, answer) in [
            ("Just an answer.", "", "Just an answer."),
            ("<think>\nfirst the plan", "first the plan", ""),
            ("<think>\nthe plan\n</think>\n\nThe answer.", "the plan", "The answer."),
            ("<think>\n\n</think>\n\nThe answer.", "", "The answer."),
            ("<thi", "", ""),
            ("<think>\nthe plan\n</thi", "the plan", ""),
            ("Use <think> in the text.", "", "Use <think> in the text."),
            ("<div> is a tag.", "", "<div> is a tag."),
            ("", "", ""),
        ] {
            assert_eq!(thinking_and_answer_so_far(written), (thinking, answer), "{written}");
        }
    }

    /// The thinking is above the answer, also with a tag split in two pieces, and takes no room when there is none.
    #[test]
    fn thinking_is_shown_above_the_answer() {
        let pieces = ["<th", "ink>\nfirst ", "the plan\n</th", "ink>\n\nThe ", "answer."];
        assert_eq!(drawn(reply(&pieces), 40), ["", "  first the plan", "", "  The answer."]);
        assert_eq!(drawn(reply(&["Just an answer."]), 40), ["", "  Just an answer."]);
        assert_eq!(drawn(reply(&["<think>\n"]), 40), [""; 0]);
    }

    /// The user's text is shown as it was typed, also when it looks like a mark of Markdown, and wraps under itself.
    #[test]
    fn message_of_the_user_is_shown_as_it_was_typed() {
        let message = Block::UserMessage("# not a title **here**".to_string());
        assert_eq!(drawn(message, 19), ["", "> # not a title", "  **here**"]);
    }

    /// A tool shows what it acts on, what it changes, the question while it is asked, and how it ended.
    #[test]
    fn tool_shows_its_change_its_question_and_its_result() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("a.txt"), "old\n").unwrap();
        let arguments = json!({"path": "a.txt", "old_text": "old", "new_text": "new"});
        let tool_use = Toolbox::new(folder.path()).unwrap().read("edit_file", &arguments.to_string());
        let mut tool = ToolOnScreen::new(tool_use);
        tool.is_asking = true;
        let question = "    allow?  y yes   n no   esc stops the turn";
        let title = "  ● edit_file  a.txt";
        assert_eq!(drawn(Block::Tool(tool), 60), ["", title, "    - old", "    + new", "", question]);
    }

    /// The result of a tool has the color of how it ended, and its other lines are under the first one.
    #[test]
    fn result_has_the_color_of_how_it_ended() {
        for (ending, color) in
            [(Ending::Done, theme::HINT), (Ending::Failed, theme::ERROR), (Ending::Denied, theme::WARNING)]
        {
            let summary = "exit code 2\nbroken".to_string();
            let text = String::new();
            let rows = rows_of_a_result(&ToolResult { text, summary, ending }, 40);
            assert_eq!(rows[0].pieces, [Piece::new("⎿ exit code 2", Style::new().fg(color))]);
            assert_eq!(rows[1].pieces, [Piece::new("  broken", Style::new().fg(color))]);
        }
    }
}
