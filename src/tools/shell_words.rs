//! How the shell reads a command line: the programs in it, and the words each one gets once the shell took the quotes
//! away and put paths where the wildcards were. A line with anything else the shell does is not read at all.

use std::fs;
use std::iter::Peekable;
use std::path::Path;
use std::str::Chars;

use glob::Pattern;

use crate::paths::with_home_expanded;

/// The operators that only join commands: with each command checked on its own, they read no more than one would.
const COMMAND_SEPARATORS: [&str; 4] = ["|", "&&", "||", ";"];

/// The characters that stand for others in a path.
const WILDCARDS: [char; 3] = ['*', '?', '['];

/// A word of a command, or an operator of the shell, such as && or >.
#[derive(Default)]
struct Word {
    /// The word without its quotes.
    text: String,
    /// Only what was out of quotes, where alone the shell takes *, ?, ~, # and the operators for more than text.
    out_of_quotes: String,
}

impl Word {
    /// Tell whether this is an operator, which out of quotes is never part of a word.
    fn is_operator(&self) -> bool {
        self.out_of_quotes.starts_with(is_operator_character)
    }

    /// Tell whether this is the operator between two commands.
    fn joins_commands(&self) -> bool {
        self.is_operator() && COMMAND_SEPARATORS.contains(&self.text.as_str())
    }

    /// Tell whether the word starts with the character, out of quotes.
    fn starts_unquoted_with(&self, character: char) -> bool {
        self.text.starts_with(character) && self.out_of_quotes.starts_with(character)
    }

    /// Tell whether the word is a number out of quotes, as the ones of 2>&1.
    fn is_a_number(&self) -> bool {
        let has_only_digits = self.text.chars().all(|character| character.is_ascii_digit());
        has_only_digits && !self.text.is_empty() && self.text == self.out_of_quotes
    }

    /// Return the words a program gets for this one: the paths its wildcards match, or else its text. None when the
    /// shell does with it something not copied here.
    fn as_the_program_gets_it(&self, working_folder: &Path) -> Option<Vec<String>> {
        // A # that starts a word hides the rest of the line, and [ matches names in ways of its own.
        if self.is_operator() || self.starts_unquoted_with('#') || self.out_of_quotes.contains('[') {
            return None;
        }
        let mut text = self.text.clone();
        if self.starts_unquoted_with('~') {
            text = with_home_expanded(&text).ok()?.into_os_string().into_string().ok()?;
        }
        if !self.out_of_quotes.contains(WILDCARDS) {
            return Some(vec![text]);
        }
        if self.text.matches(WILDCARDS).count() != self.out_of_quotes.matches(WILDCARDS).count() {
            return None;
        }
        let paths = paths_that_match(&text, working_folder)?;
        if paths.is_empty() {
            return Some(vec![text]);
        }
        Some(paths)
    }
}

/// Return the commands of the line, each as the words its program gets, from the name on. None when the line does more
/// than run programs that read: a redirect to a file, a variable, a command inside another, a quote left open.
pub fn commands_in(line: &str, working_folder: &Path) -> Option<Vec<Vec<String>>> {
    // $ and ` run a command even between double quotes, { } turn into more words, and a new line starts a command.
    if line.contains(['$', '`', '{', '}', '\n', '\r']) {
        return None;
    }
    let words = without_harmless_redirects(words_of(line)?);
    let mut commands = Vec::new();
    for words_of_a_command in words.split(Word::joins_commands) {
        let mut words_the_program_gets = Vec::new();
        for word in words_of_a_command {
            words_the_program_gets.extend(word.as_the_program_gets_it(working_folder)?);
        }
        commands.push(words_the_program_gets);
    }
    Some(commands)
}

/// Split the line into words and operators, or return None when a quote is left open.
fn words_of(line: &str) -> Option<Vec<Word>> {
    let mut words = Vec::new();
    let mut characters = line.chars().peekable();
    while let Some(&next) = characters.peek() {
        if is_space(next) {
            characters.next();
        } else if is_operator_character(next) {
            words.push(operator_in(&mut characters));
        } else {
            let word = word_in(&mut characters)?;
            // The first number of 2>&1 is the output that goes elsewhere, and the program does not get it.
            let is_an_output = word.is_a_number() && characters.peek() == Some(&'>');
            if !is_an_output {
                words.push(word);
            }
        }
    }
    Some(words)
}

/// Tell whether the character separates two words.
fn is_space(character: char) -> bool {
    character == ' ' || character == '\t'
}

/// Tell whether the character is one of those the operators of the shell are made of.
fn is_operator_character(character: char) -> bool {
    "();<>|&".contains(character)
}

/// Read the operator that comes next.
fn operator_in(characters: &mut Peekable<Chars>) -> Word {
    let mut operator = Word::default();
    while let Some(character) = characters.next_if(|next| is_operator_character(*next)) {
        operator.text.push(character);
        operator.out_of_quotes.push(character);
    }
    operator
}

/// Read the word that comes next, up to a space or an operator, or return None when a quote in it is left open.
fn word_in(characters: &mut Peekable<Chars>) -> Option<Word> {
    let mut word = Word::default();
    while let Some(character) = characters.next_if(|next| !is_space(*next) && !is_operator_character(*next)) {
        match character {
            '\'' => word.text.push_str(&single_quoted_in(characters)?),
            '"' => word.text.push_str(&double_quoted_in(characters)?),
            '\\' => word.text.push(characters.next()?),
            _ => {
                word.text.push(character);
                word.out_of_quotes.push(character);
            }
        }
    }
    Some(word)
}

/// Read up to the single quote that closes; in between, everything is text.
fn single_quoted_in(characters: &mut Peekable<Chars>) -> Option<String> {
    let mut quoted = String::new();
    loop {
        match characters.next()? {
            '\'' => return Some(quoted),
            character => quoted.push(character),
        }
    }
}

/// Read up to the double quote that closes; in between, a backslash only escapes a double quote or another backslash.
fn double_quoted_in(characters: &mut Peekable<Chars>) -> Option<String> {
    let mut quoted = String::new();
    loop {
        match characters.next()? {
            '"' => return Some(quoted),
            '\\' => {
                let escaped = characters.next()?;
                if escaped != '"' && escaped != '\\' {
                    quoted.push('\\');
                }
                quoted.push(escaped);
            }
            character => quoted.push(character),
        }
    }
}

/// Return the words without the redirects that write no file: to /dev/null, or into another output, as 2>&1.
fn without_harmless_redirects(words: Vec<Word>) -> Vec<Word> {
    let mut kept: Vec<Word> = Vec::new();
    for word in words {
        let previous = match kept.last() {
            Some(previous) if previous.is_operator() => previous.text.as_str(),
            _ => "",
        };
        let to_nowhere = word.text == "/dev/null" && [">", ">>", "&>", "&>>"].contains(&previous);
        // >& followed by a name, not a number, writes both outputs to that file.
        let into_another_output = word.is_a_number() && previous == ">&";
        if to_nowhere || into_another_output {
            kept.pop();
        } else {
            kept.push(word);
        }
    }
    kept
}

/// Return the paths that the wildcards of the text match, each written the way the text is. None when there are too
/// many of them to look at, or one has a name that is not text.
fn paths_that_match(text: &str, working_folder: &Path) -> Option<Vec<String>> {
    let mut paths = vec![String::new()];
    for (position, part) in text.split('/').enumerate() {
        let slash = if position == 0 { "" } else { "/" };
        let mut longer_paths = Vec::new();
        for path in paths {
            let folder = format!("{path}{slash}");
            for name in names_that_match(part, &working_folder.join(&folder))? {
                longer_paths.push(format!("{folder}{name}"));
            }
            if longer_paths.len() > 20_000 {
                return None;
            }
        }
        paths = longer_paths;
    }
    // A part without wildcards, as the last one of */notes.txt, was added without looking for it.
    paths.retain(|path| fs::symlink_metadata(working_folder.join(path)).is_ok());
    Some(paths)
}

/// Return the names of the folder that a part of a path matches, or the part itself when it has no wildcards.
fn names_that_match(part: &str, folder: &Path) -> Option<Vec<String>> {
    if !part.contains(WILDCARDS) {
        return Some(vec![part.to_string()]);
    }
    // To the shell ** is the same as *, and to the pattern it is not.
    let mut part = part.to_string();
    while part.contains("**") {
        part = part.replace("**", "*");
    }
    let pattern = Pattern::new(&part).ok()?;
    let mut names = vec![".".to_string(), "..".to_string()];
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        names.push(entry.file_name().into_string().ok()?);
    }
    // A name that starts with a dot is only matched by a part that starts with one too.
    names.retain(|name| pattern.matches(name) && name.starts_with('.') == part.starts_with('.'));
    names.sort();
    Some(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the commands of a line read in a folder with three files, one of them hidden, and a folder.
    fn read(line: &str) -> Option<Vec<Vec<String>>> {
        let folder = tempfile::tempdir().unwrap();
        fs::create_dir(folder.path().join("src")).unwrap();
        for name in ["a.txt", "b.txt", ".hidden", "src/main.rs"] {
            fs::write(folder.path().join(name), "text").unwrap();
        }
        commands_in(line, folder.path())
    }

    /// Each program gets its words as the shell gives them: without quotes, and with paths in place of wildcards.
    #[test]
    fn programs_get_their_words_as_the_shell_gives_them() {
        for (line, expected) in [
            ("cat 'a b' \"c \\\" d\" e\\ f", vec![vec!["cat", "a b", "c \" d", "e f"]]),
            ("ls *", vec![vec!["ls", "a.txt", "b.txt", "src"]]),
            ("ls .*", vec![vec!["ls", ".", "..", ".hidden"]]),
            ("ls ?.txt */*.rs *.md", vec![vec!["ls", "a.txt", "b.txt", "src/main.rs", "*.md"]]),
            ("ls '*' \\*", vec![vec!["ls", "*", "*"]]),
            ("ls */main.rs", vec![vec!["ls", "src/main.rs"]]),
            ("cat a.txt 2>&1 | wc -l; ls 2>/dev/null", vec![vec!["cat", "a.txt"], vec!["wc", "-l"], vec!["ls"]]),
            ("grep '|' a#b \"2\"", vec![vec!["grep", "|", "a#b", "2"]]),
            ("ls ''", vec![vec!["ls", ""]]),
        ] {
            assert_eq!(read(line).unwrap(), expected, "{line}");
        }
    }

    /// A line that does anything else is not read: writing, running a command inside, hiding the rest of the line.
    #[test]
    fn line_that_does_anything_else_is_not_read() {
        for line in [
            "ls > a.txt",
            "ls >& a.txt",
            "ls >&\u{b2}",
            "ls >&'2'",
            "ls & ls",
            "ls < a.txt",
            "(ls)",
            "ls $HOME",
            "ls `ls`",
            "ls {a,b}",
            "ls\nls",
            "ls 'a",
            "ls \"a",
            "ls \\",
            "ls # a comment",
            "ls [ab].txt",
            "ls '['*",
            "ls ~someone",
        ] {
            assert_eq!(read(line), None, "{line}");
        }
    }
}
