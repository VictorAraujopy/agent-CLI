//! The colors of code: syntect reads it with the grammars of bat, and each kind of word gets a color of the screen.

use std::str::FromStr;

use ratatui::style::{Modifier, Style};
use syntect::highlighting::{
    Color as SyntectColor, FontStyle, HighlightIterator, HighlightState, Highlighter as SyntectHighlighter,
    ScopeSelectors, StyleModifier, Theme, ThemeItem,
};
use syntect::parsing::{ParseState, ScopeStack, SyntaxReference, SyntaxSet};

use crate::AppResult;
use crate::screen::rows::Piece;
use crate::screen::theme;

const PLAIN: u32 = 0xffffff;
const NAME: u32 = 0xc26172;
const KEYWORD: u32 = 0xe46f7e;
const STRING: u32 = 0x87bf8e;
const INSIDE_A_STRING: u32 = 0x95d49d;
const CONSTANT: u32 = 0x79ab7f;
const DEFINITION: u32 = 0xe5c281;

/// The color of each kind of word, named as the grammars do. The most specific name that matches wins.
const COLORS_BY_KIND: [(&str, u32, FontStyle); 32] = [
    ("source", NAME, FontStyle::empty()),
    ("source.shell, text", PLAIN, FontStyle::empty()),
    ("comment", 0x9c9c9d, FontStyle::empty()),
    ("comment.block.documentation, comment.line.documentation", CONSTANT, FontStyle::ITALIC),
    ("string", STRING, FontStyle::empty()),
    ("constant.character.escape, constant.other.placeholder", INSIDE_A_STRING, FontStyle::empty()),
    ("punctuation.section.interpolation, storage.type.string", INSIDE_A_STRING, FontStyle::empty()),
    ("constant.language", CONSTANT, FontStyle::BOLD),
    ("constant.numeric", DEFINITION, FontStyle::empty()),
    ("keyword, storage", KEYWORD, FontStyle::empty()),
    ("keyword.operator", PLAIN, FontStyle::BOLD),
    ("source.shell keyword.operator", PLAIN, FontStyle::empty()),
    ("keyword.operator.word, source.python keyword.operator.logical", 0xff8994, FontStyle::BOLD),
    ("keyword.control.loop.for.in", 0xff8994, FontStyle::BOLD),
    ("entity.name.function, support.macro", DEFINITION, FontStyle::UNDERLINE),
    ("entity.name.class, entity.name.struct, entity.name.enum", DEFINITION, FontStyle::BOLD),
    ("entity.name.trait, entity.name.type, entity.name.interface", DEFINITION, FontStyle::BOLD),
    ("entity.name.tag, meta.mapping.key.json string", NAME, FontStyle::BOLD),
    ("entity.other.attribute-name", DEFINITION, FontStyle::empty()),
    ("meta.annotation", NAME, FontStyle::BOLD),
    ("support.function, support.type, variable.language", KEYWORD, FontStyle::empty()),
    ("source.rust support.function", NAME, FontStyle::empty()),
    ("source.shell variable, source.shell variable.function", PLAIN, FontStyle::empty()),
    ("variable.other.readwrite.shell", 0x945d67, FontStyle::empty()),
    ("punctuation.definition.variable.shell", 0x945d67, FontStyle::empty()),
    ("punctuation.section, punctuation.separator", PLAIN, FontStyle::empty()),
    ("punctuation.separator.decimal", DEFINITION, FontStyle::empty()),
    ("punctuation.terminator, punctuation.accessor", PLAIN, FontStyle::empty()),
    ("punctuation.definition.generic", PLAIN, FontStyle::empty()),
    ("markup.inserted", 0x5fbf6b, FontStyle::empty()),
    ("markup.deleted", 0xff4d5e, FontStyle::empty()),
    ("meta.diff.range", KEYWORD, FontStyle::empty()),
];

/// The grammars of the languages, and the color of each kind of word.
pub struct Highlighter {
    grammars: SyntaxSet,
    theme: Theme,
}

/// The code blocks of a reply, in order, with the colors already found.
#[derive(Default)]
pub struct CodeBlocks {
    blocks: Vec<ColoredCode>,
}

/// A code block with its colors. While the model writes it only the new lines are read, and not all of it again.
struct ColoredCode {
    language: String,
    /// The lines already read, whole.
    source: String,
    lines: Vec<Vec<Piece>>,
    /// Where the grammar is after those lines, or None when no grammar knows the language.
    position: Option<Position>,
}

/// Where the grammar is in a code: what is open, such as a string that goes on, and the colors of it.
#[derive(Clone)]
struct Position {
    parsing: ParseState,
    coloring: HighlightState,
}

impl Highlighter {
    /// Load the grammars and the colors.
    pub fn new() -> AppResult<Highlighter> {
        let mut theme = Theme::default();
        for (kinds, color, font_style) in COLORS_BY_KIND {
            theme.scopes.push(ThemeItem {
                scope: ScopeSelectors::from_str(kinds)?,
                style: StyleModifier {
                    foreground: Some(syntect_color(color)),
                    background: None,
                    font_style: Some(font_style),
                },
            });
        }
        theme.settings.foreground = Some(syntect_color(PLAIN));
        Ok(Highlighter { grammars: two_face::syntax::extra_no_newlines(), theme })
    }

    /// Return the grammar of the language as it is named after the marks that open a code block.
    fn grammar_of(&self, language: &str) -> Option<&SyntaxReference> {
        let name = match language {
            "shell" | "console" | "shell-session" => "bash",
            "jsx" => "js",
            "csharp" => "cs",
            "powershell" => "ps1",
            _ => language,
        };
        self.grammars.find_syntax_by_token(name)
    }

    /// Return where a code in the language starts, or None when no grammar knows it.
    fn start_of(&self, language: &str) -> Option<Position> {
        let grammar = self.grammar_of(language)?;
        let highlighter = SyntectHighlighter::new(&self.theme);
        Some(Position {
            parsing: ParseState::new(grammar),
            coloring: HighlightState::new(&highlighter, ScopeStack::new()),
        })
    }

    /// Return the line in its colors, and move the position after it. With no position the line is plain text.
    fn colored(&self, line: &str, position: &mut Option<Position>) -> Vec<Piece> {
        let plain_text = Style::new().fg(theme_color(PLAIN)).bg(theme::CODE_BACKGROUND);
        let Some(Position { parsing, coloring }) = position else {
            return vec![Piece::new(line, plain_text)];
        };
        // A line the grammar cannot read is still shown.
        let Ok(kinds) = parsing.parse_line(line, &self.grammars) else {
            return vec![Piece::new(line, plain_text)];
        };
        let highlighter = SyntectHighlighter::new(&self.theme);
        let mut pieces = Vec::new();
        for (style, text) in HighlightIterator::new(coloring, &kinds, line, &highlighter) {
            pieces.push(Piece::new(text, screen_style(style)));
        }
        pieces
    }
}

impl CodeBlocks {
    /// Return the lines of the code block of that number in their colors.
    pub fn lines(&mut self, number: usize, language: &str, code: &str, highlighter: &Highlighter) -> Vec<Vec<Piece>> {
        if self.blocks.len() <= number {
            self.blocks.push(ColoredCode::new(language, highlighter));
        }
        let Some(block) = self.blocks.get_mut(number) else {
            return Vec::new();
        };
        if block.language != language || !code.starts_with(&block.source) {
            *block = ColoredCode::new(language, highlighter);
        }
        block.lines_of(code, highlighter)
    }
}

impl ColoredCode {
    /// Return a block of the language with no line read yet.
    fn new(language: &str, highlighter: &Highlighter) -> ColoredCode {
        ColoredCode {
            language: language.to_string(),
            source: String::new(),
            lines: Vec::new(),
            position: highlighter.start_of(language),
        }
    }

    /// Return the lines of the code, which starts with what was already read.
    fn lines_of(&mut self, code: &str, highlighter: &Highlighter) -> Vec<Vec<Piece>> {
        for line in code[self.source.len()..].split_inclusive('\n') {
            let Some(whole_line) = line.strip_suffix('\n') else {
                // The model is still writing this line, so it is read again the next time.
                let mut lines = self.lines.clone();
                lines.push(highlighter.colored(line, &mut self.position.clone()));
                return lines;
            };
            self.lines.push(highlighter.colored(whole_line, &mut self.position));
            self.source.push_str(line);
        }
        self.lines.clone()
    }
}

/// Return a color as the grammars take it.
fn syntect_color(color: u32) -> SyntectColor {
    let [_, r, g, b] = color.to_be_bytes();
    SyntectColor { r, g, b, a: 255 }
}

/// Return a color as the screen takes it.
fn theme_color(color: u32) -> ratatui::style::Color {
    ratatui::style::Color::from_u32(color)
}

/// Return the style the screen draws for the one the grammars gave.
fn screen_style(style: syntect::highlighting::Style) -> Style {
    let SyntectColor { r, g, b, .. } = style.foreground;
    let mut modifiers = Modifier::empty();
    for (font_style, modifier) in [
        (FontStyle::BOLD, Modifier::BOLD),
        (FontStyle::ITALIC, Modifier::ITALIC),
        (FontStyle::UNDERLINE, Modifier::UNDERLINED),
    ] {
        if style.font_style.contains(font_style) {
            modifiers |= modifier;
        }
    }
    let color = ratatui::style::Color::Rgb(r, g, b);
    Style::new().fg(color).bg(theme::CODE_BACKGROUND).add_modifier(modifiers)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the word of a code as it is colored: its color and its modifiers.
    fn style_of(word: &str, language: &str, code: &str) -> Style {
        let highlighter = Highlighter::new().unwrap();
        let lines = CodeBlocks::default().lines(0, language, code, &highlighter);
        let pieces = lines.concat();
        pieces.iter().find(|piece| piece.text == word).unwrap_or_else(|| panic!("no {word} in {pieces:?}")).style
    }

    /// Each kind of word gets its color, whatever the language calls it.
    #[test]
    fn words_get_the_color_of_their_kind() {
        let python = "def greet(name):\n    return name and 1.5  # note\n";
        for (word, language, code, color, modifier) in [
            ("def", "python", python, KEYWORD, Modifier::empty()),
            ("greet", "python", python, DEFINITION, Modifier::UNDERLINED),
            ("name", "python", python, NAME, Modifier::empty()),
            ("and", "python", python, 0xff8994, Modifier::BOLD),
            (" note", "python", python, 0x9c9c9d, Modifier::empty()),
            ("true", "json", "{\"a\": true}", CONSTANT, Modifier::BOLD),
            ("a", "json", "{\"a\": true}", NAME, Modifier::BOLD),
            ("echo", "shell", "echo $HOME", KEYWORD, Modifier::empty()),
            ("anything at all", "no-such-language", "anything at all", PLAIN, Modifier::empty()),
        ] {
            let expected = Style::new().fg(theme_color(color)).bg(theme::CODE_BACKGROUND).add_modifier(modifier);
            assert_eq!(style_of(word, language, code), expected, "{word}");
        }
    }

    /// A block that grows piece by piece ends with the colors it has when read whole, and so does one replaced.
    #[test]
    fn code_that_grows_gets_the_colors_of_the_whole() {
        let highlighter = Highlighter::new().unwrap();
        let code = "text = \"\"\"a string\nthat goes on\"\"\"\nnumber = 1\n";
        let whole = CodeBlocks::default().lines(0, "python", code, &highlighter);
        let mut growing = CodeBlocks::default();
        growing.lines(0, "python", "something else\n", &highlighter);
        for end in 0..=code.len() {
            growing.lines(0, "python", &code[..end], &highlighter);
        }
        assert_eq!(growing.lines(0, "python", code, &highlighter), whole);
        assert_eq!(whole.len(), 3);
    }
}
