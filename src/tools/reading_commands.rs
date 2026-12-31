//! How run_command tells a command that only reads, and nothing secret, which runs without asking the user.
//! When in doubt the answer is no, which only makes the user be asked.

use std::fs;
use std::path::{Path, PathBuf};

use crate::tools::shell_words::commands_in;
use crate::tools::tool::{is_secret, leads_to_a_secret};

/// The commands that only read, each with the options that would make it run a program, write a file, or follow
/// links inside the folders it searches, where the look for secrets does not go.
const READING_COMMANDS: [(&str, &[&str]); 11] = [
    ("pwd", &[]),
    ("ls", &[]),
    ("cat", &[]),
    ("head", &[]),
    ("tail", &[]),
    ("wc", &[]),
    ("du", &[]),
    ("mdfind", &[]),
    ("grep", &["-R", "-S", "--dereference-recursive"]),
    ("rg", &["-L", "--follow", "--pre", "--hostname-bin"]),
    ("find", &["-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls", "-fprint", "-fprint0", "-fprintf"]),
];

/// The usual long options of grep and rg that take no value.
const FLAGS_OF_A_SEARCH: [&str; 14] = [
    "--count",
    "--extended-regexp",
    "--files-with-matches",
    "--fixed-strings",
    "--hidden",
    "--ignore-case",
    "--line-number",
    "--no-filename",
    "--no-heading",
    "--no-ignore",
    "--only-matching",
    "--recursive",
    "--with-filename",
    "--word-regexp",
];

/// Tell whether the command only reads, and nothing secret, so it can run without asking.
pub fn only_reads(command: &str, working_folder: &Path) -> bool {
    match commands_in(command, working_folder) {
        Some(commands) => commands.iter().all(|words| reads_no_secret(words, working_folder)),
        None => false,
    }
}

/// Tell whether one command of the line is a reading command, with no option it forbids, that reaches no secret.
fn reads_no_secret(words: &[String], working_folder: &Path) -> bool {
    let Some((program, arguments)) = words.split_first() else {
        return false;
    };
    let Some((_, forbidden_options)) = READING_COMMANDS.iter().find(|(name, _)| name == program) else {
        return false;
    };
    for argument in arguments {
        if forbidden_options.iter().any(|option| turns_on(argument, option)) {
            return false;
        }
        if paths_in(argument).iter().any(|path| leads_to_a_secret(&working_folder.join(path))) {
            return false;
        }
    }
    if searches_inside_files(program, arguments) {
        return finds_no_secret_inside(program, arguments, working_folder);
    }
    true
}

/// Tell whether the word turns the option on: whole, abbreviated, with a value or among other one-letter options.
fn turns_on(word: &str, option: &str) -> bool {
    if option.starts_with("--") {
        let name = word.split('=').next().unwrap_or_default();
        return name.len() > 2 && option.starts_with(name);
    }
    if option.len() == 2 {
        let has_one_letter_options = word.starts_with('-') && !word.starts_with("--");
        return has_one_letter_options && word[1..].contains(&option[1..]);
    }
    word == option
}

/// Return the paths an argument may be: itself and, in an option, the value it may hold, as in -f.env and --file=.env.
fn paths_in(argument: &str) -> Vec<&str> {
    let mut paths = vec![argument];
    if let Some((_, value)) = argument.split_once('=') {
        paths.push(value);
    }
    if argument.starts_with('-') && !argument.starts_with("--") {
        // In -nf.env the value may start after any letter.
        for (position, _) in argument.char_indices().skip(2) {
            paths.push(&argument[position..]);
        }
    }
    paths
}

/// Tell whether the command reads every file under the folders it names: rg always, grep when recursive.
fn searches_inside_files(program: &str, arguments: &[String]) -> bool {
    let recursive_options = ["-r", "--recursive", "-d", "--directories"];
    let is_recursive = |word: &String| recursive_options.iter().any(|option| turns_on(word, option));
    program == "rg" || (program == "grep" && arguments.iter().any(is_recursive))
}

/// Tell whether no folder that a recursive search goes through may hold a secret it reads.
fn finds_no_secret_inside(program: &str, arguments: &[String], working_folder: &Path) -> bool {
    let name_endings = included_endings(program, arguments);
    let paths = paths_searched(program, arguments, working_folder);
    !paths.iter().any(|path| may_hold_a_secret(path, &name_endings, 20_000))
}

/// Return the paths a recursive search goes through: every word that may be one and, when the search may name none,
/// the working folder.
fn paths_searched(program: &str, arguments: &[String], working_folder: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for argument in arguments {
        paths.push(working_folder.join(argument));
    }
    let mut words_besides_options = 0;
    let mut words_before_the_paths = 1;
    for word in words_that_are_no_value(program, arguments) {
        if !word.starts_with('-') {
            words_besides_options += 1;
        } else if gives_the_pattern(program, word) {
            words_before_the_paths = 0;
        }
    }
    if words_besides_options <= words_before_the_paths {
        paths.push(working_folder.to_path_buf());
    }
    paths
}

/// Return the arguments that are surely not the value of the option before them, up to a --, which ends the options.
fn words_that_are_no_value<'a>(program: &str, arguments: &'a [String]) -> Vec<&'a str> {
    let mut words = Vec::new();
    let mut previous = "";
    for argument in arguments {
        if argument == "--" {
            break;
        }
        if !may_take_the_next_word(program, previous) {
            words.push(argument.as_str());
        }
        previous = argument;
    }
    words
}

/// Return the one-letter option of the word that takes a value, and the value when it is in the same word: -rnA3 gives
/// A and 3, -rnA gives A and no text, and -rn gives None.
fn letter_and_value<'a>(program: &str, word: &'a str) -> Option<(char, &'a str)> {
    if !word.starts_with('-') || word.starts_with("--") {
        return None;
    }
    let letters_with_a_value = if program == "rg" { "ABCdEefgjMmrTt" } else { "ABCDdefm" };
    let (position, letter) = word.char_indices().find(|(_, letter)| letters_with_a_value.contains(*letter))?;
    Some((letter, &word[position + 1..]))
}

/// Tell whether the option gives what to search for, which then is not the first word: -e and -f do.
fn gives_the_pattern(program: &str, option: &str) -> bool {
    let is_short = matches!(letter_and_value(program, option), Some(('e' | 'f', _)));
    is_short || turns_on(option, "--regexp") || turns_on(option, "--file")
}

/// Tell whether the option may take the next word as its value, as -A 3 and --glob '*.rs' do.
fn may_take_the_next_word(program: &str, option: &str) -> bool {
    if option.starts_with("--") {
        return !option.contains('=') && !FLAGS_OF_A_SEARCH.contains(&option);
    }
    matches!(letter_and_value(program, option), Some((_, "")))
}

/// Return the name endings that grep --include='*.rs' limits its search to; with none it may read any file.
fn included_endings(program: &str, arguments: &[String]) -> Vec<String> {
    let mut endings = Vec::new();
    for word in words_that_are_no_value(program, arguments) {
        let Some((_, pattern)) = word.split_once('=') else {
            continue;
        };
        if program != "grep" || !turns_on(word, "--include") {
            continue;
        }
        let ending = pattern.trim_start_matches('*');
        // grep matches the whole path too: *config* reads config/.env, which only an ending is sure to leave out.
        if ending.contains(['*', '?', '[', '\\', '/']) {
            return Vec::new();
        }
        endings.push(ending.to_string());
    }
    endings
}

/// Tell whether a secret file the search reads is under the folder, or there are too many entries to look through.
fn may_hold_a_secret(folder: &Path, name_endings: &[String], most_entries: usize) -> bool {
    let mut entries_seen = 0;
    let mut folders_to_look_in = vec![folder.to_path_buf()];
    while let Some(folder) = folders_to_look_in.pop() {
        // What cannot be opened here cannot be read by the command either.
        let Ok(entries) = fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries.flatten() {
            entries_seen += 1;
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                folders_to_look_in.push(entry.path());
            } else if is_read(&entry.file_name().to_string_lossy(), name_endings) && is_secret(&entry.path()) {
                return true;
            }
        }
        if entries_seen > most_entries {
            return true;
        }
    }
    false
}

/// Tell whether a recursive search reads the file of that name: every file, or only those with one of the endings.
fn is_read(name: &str, name_endings: &[String]) -> bool {
    name_endings.is_empty() || name_endings.iter().any(|ending| name.ends_with(ending))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use tempfile::TempDir;

    use super::*;

    /// Return a folder with those files, whose folders are created on the way.
    fn folder_with(files: &[&str]) -> TempDir {
        let folder = tempfile::tempdir().unwrap();
        for file in files {
            let path = folder.path().join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "text\n").unwrap();
        }
        folder
    }

    /// Check that each command runs without asking in the folder.
    fn check_these_run(folder: &TempDir, commands: &[&str]) {
        for command in commands {
            assert!(only_reads(command, folder.path()), "should run: {command}");
        }
    }

    /// Check that the user is asked about each command in the folder.
    fn check_these_ask(folder: &TempDir, commands: &[&str]) {
        for command in commands {
            assert!(!only_reads(command, folder.path()), "should ask: {command}");
        }
    }

    /// Looking for and reading files, in the folder or anywhere else, alone or joined to others, needs no answer.
    #[test]
    fn commands_that_only_read_run() {
        let folder = folder_with(&["src/main.py", "notes.txt"]);
        check_these_run(
            &folder,
            &[
                "pwd",
                "ls -la src",
                "head -n 20 notes.txt | wc -l",
                "pwd && ls -la",
                "ls src; cat notes.txt",
                "cat notes.txt || ls",
                "grep -rn 'TODO; later' . | head -5",
                "grep -rn \"a|b\" src",
                "grep -n '[a-z]*' notes.txt",
                "rg -n main --glob '*.py'",
                "find . -name '*.py' -type f 2>/dev/null",
                "find . -name '*.py' &>/dev/null",
                "ls -la src 2>&1",
                "find . -maxdepth 2 \\( -name '*.pdf' -o -name '*.docx' \\) -type f",
                "grep -rn \"def main(\" .",
                "tail -n 5 src/*.py",
                "cat /etc/hosts",
                "cat ../notes.txt",
                "ls /",
                "find -L ~ -name '*.pdf'",
                "mdfind -name cv",
                "du -sh ..",
                "grep --file=/etc/hosts word notes.txt",
            ],
        );
    }

    /// Anything else asks: another program, a file written, a command inside another, an option that runs a program.
    #[test]
    fn commands_that_can_change_something_or_run_a_program_ask() {
        let folder = folder_with(&["src/main.py", "notes.txt"]);
        check_these_ask(
            &folder,
            &[
                "rm notes.txt",
                "echo hi",
                "ls; rm notes.txt",
                "ls && rm notes.txt",
                "ls || rm notes.txt",
                "ls & rm notes.txt",
                "ls > files.txt",
                "ls >&files.txt",
                "ls 2>&1 > files.txt",
                "cat notes.txt | sh",
                "ls |",
                "ls &&",
                "",
                "ls ;; cat notes.txt",
                "(rm notes.txt)",
                "ls && (rm notes.txt)",
                "ls () ( rm notes.txt ) ; ls",
                "find . -name '*.py' -exec grep -l Catalog {} \\;",
                "ls $(rm notes.txt)",
                "grep \"$(rm notes.txt)\" .",
                "ls `rm notes.txt`",
                "ls\nrm notes.txt",
                "ls notes#;rm notes.txt",
                "cat 'notes.txt",
                "find . -delete",
                "find . -name '*.txt' -exec rm",
                "rg --pre ./script main",
                "rg --pre=script main",
            ],
        );
    }

    /// A key, a .env or another secret place asks, and so do the options that follow links where no check looks.
    #[test]
    fn commands_that_reach_a_secret_or_follow_links_ask() {
        let folder = folder_with(&["src/main.py", "notes.txt"]);
        check_these_ask(
            &folder,
            &[
                "cat ~/.ssh/id_rsa",
                "ls ~/.ssh",
                "cat .env",
                "cat .ENV",
                "head config/.env.local",
                "cat ~/.aws/credentials",
                "cat ~/.netrc",
                "cat ~/.gnupg/pubring.kbx",
                "cat ~/.agent-cli/history.db",
                "grep KEY .env",
                "find . -name .env",
                "grep --file=~/.ssh/id_rsa word notes.txt",
                "grep -f.env word notes.txt",
                "grep -nf.env word notes.txt",
                "cat ~someone/notes.txt",
                "cat $HOME/.ssh/id_rsa",
                "cat {notes.txt,.env}",
                "grep -R word .",
                "grep -rS word .",
                "grep --dereference word .",
                "rg -L word",
            ],
        );
    }

    /// A link to a secret asks, also when only a wildcard reaches it, and so does a secret that is itself a link.
    #[test]
    fn links_are_followed_to_what_they_lead_to() {
        let folder = folder_with(&["keys/.ssh/id_rsa", "plain.txt", "shared/settings", "linked/a", "project/a"]);
        let path = |name: &str| folder.path().join(name);
        symlink(path("keys/.ssh/id_rsa"), path("project/notes.txt")).unwrap();
        symlink(path("shared/settings"), path("linked/.env")).unwrap();
        check_these_ask(
            &folder,
            &["cat project/notes.txt", "cat project/*", "cat project/no?es.txt", "cat linked/.env"],
        );
        fs::remove_file(path("project/notes.txt")).unwrap();
        symlink(path("plain.txt"), path("project/notes.txt")).unwrap();
        check_these_run(&folder, &["cat project/*", "cat shared/settings"]);
    }

    /// Wildcards reach what the shell gives the program: hidden files only after a dot, and .. as well.
    #[test]
    fn wildcards_reach_what_the_shell_gives_the_program() {
        let folder = folder_with(&["config/.env", "config/app.toml", "src/main.py", "tricks/--pre=sh", "tricks/a.txt"]);
        check_these_run(&folder, &["cat config/*", "head src/*", "grep -n x src/*.py"]);
        check_these_ask(
            &folder,
            &[
                "cat config/.*",
                "cat config/.e*",
                "cat config/?env config/.?nv",
                "cat config/.e[^x]v",
                "cat config/.en[[:alpha:]]",
                // Every name of the parent folder comes with src/.., the one of a folder with a secret.
                "grep -r KEY src/.*",
                // The shell gives rg the name of the file as if it were an option.
                "rg x tricks/* --pre=sh",
            ],
        );
        assert!(!only_reads("rg x *", &folder.path().join("tricks")), "a file named as an option");
    }

    /// grep -r and rg read every file under a folder: one that holds a secret, at any depth, asks.
    #[test]
    fn search_where_a_secret_is_asks() {
        let folder = folder_with(&["config/.env", "src/main.py", "clean/a.txt", "2"]);
        check_these_run(
            &folder,
            &[
                "grep -rn KEY src",
                "grep -r -i --include='*.py' KEY .",
                "grep -rn -e KEY src",
                "grep -rn -A 3 KEY src",
                "rg KEY src",
                "rg KEY src -g '*.py'",
                "rg --hidden KEY src",
                "grep KEY src/main.py",
                "grep -rn KEY src/main.py 2>/dev/null",
            ],
        );
        check_these_ask(
            &folder,
            &[
                "grep -rn KEY .",
                "grep -r KEY",
                "grep --recursive KEY .",
                "grep -d recurse KEY .",
                "rg KEY",
                "grep -rn KEY src config",
                "grep -r --include='*.py' --include='.env*' KEY .",
                "grep -r --include '*.py' KEY .",
                "rg --include='*.py' KEY",
            ],
        );
    }

    /// A search that names no folder goes through the working one, however many words it has.
    #[test]
    fn search_that_only_seems_to_name_a_folder_asks() {
        let folder = folder_with(&["config/.env", "src/main.py", "clean/a.txt", "2"]);
        check_these_ask(
            &folder,
            &[
                "grep -r src",
                "grep -r -e src",
                "grep -rn -e KEY -e src",
                "grep -rn src 2>/dev/null",
                "grep -rn src # clean",
                "grep -rn -A 3 src",
                "grep -rn KEY --exclude src",
                "grep -rn src --exclude -e",
                "grep -rn c* src",
                "rg KEY -g src -g '.e*' --hidden",
                "rg -Tmake src",
            ],
        );
    }

    /// Only an ending is sure to leave a secret out: grep also matches the whole path, and brackets its own way.
    #[test]
    fn names_included_leave_a_secret_out_only_by_their_ending() {
        let folder = folder_with(&["config/.env", "src/main.py"]);
        check_these_run(&folder, &["grep -rn KEY --include='*.toml' .", "grep -rn KEY --include=Makefile ."]);
        check_these_ask(
            &folder,
            &[
                "grep -rn KEY --include='*config*' .",
                "grep -rn KEY --include='.e[^x]v' .",
                "grep -rn KEY --include='*' .",
                "grep -rn KEY --exclude --include='*.py' .",
                "grep -rn KEY -- . --include='*.py'",
            ],
        );
    }

    /// A folder with more entries than the look for secrets goes through asks, since a secret could be past them.
    #[test]
    fn folder_too_big_to_look_through_may_hold_a_secret() {
        let folder = folder_with(&["a.txt", "b.txt", "c.txt"]);
        assert!(may_hold_a_secret(folder.path(), &[], 2));
        assert!(!may_hold_a_secret(folder.path(), &[], 3));
        let folders = folder_with(&["d/x", "e/x", "f/x", "g/x"]);
        assert!(may_hold_a_secret(folders.path(), &[], 3));
        assert!(!may_hold_a_secret(folders.path(), &[], 8));
    }
}
