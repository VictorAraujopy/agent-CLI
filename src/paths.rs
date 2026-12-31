//! What the standard library leaves out about paths: ~ as the home folder, and links followed in any path.

use std::env;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use crate::AppResult;

/// Return the folder of the user, where the history is kept and ~ points to.
pub fn home_folder() -> AppResult<PathBuf> {
    match env::home_dir() {
        Some(home) => Ok(home),
        None => Err("the home folder of this user was not found".into()),
    }
}

/// Return the path with a leading ~ replaced by the home folder; the ~ of another user, as in ~ana, is an error.
pub fn with_home_expanded(path_written: &str) -> AppResult<PathBuf> {
    let Some(after_the_tilde) = path_written.strip_prefix('~') else {
        return Ok(PathBuf::from(path_written));
    };
    if !after_the_tilde.is_empty() && !after_the_tilde.starts_with('/') {
        return Err("only ~ alone or ~/ stand for a home folder".into());
    }
    Ok(home_folder()?.join(after_the_tilde.trim_start_matches('/')))
}

/// Return an absolute path with every link followed and every .. undone, also where nothing exists yet.
pub fn with_links_followed(path: &Path) -> io::Result<PathBuf> {
    // What exists comes with the names it has on the disk, which on a Mac opens .ENV as .env.
    if let Ok(path_on_the_disk) = fs::canonicalize(path) {
        return Ok(path_on_the_disk);
    }
    let mut links_left = 40;
    follow_links(path, &mut links_left)
}

/// Follow each part of the path, counting the links down to zero, which only links that point in circles reach.
fn follow_links(path: &Path, links_left: &mut u32) -> io::Result<PathBuf> {
    let mut followed = PathBuf::from("/");
    for part in path.components() {
        match part {
            Component::ParentDir => {
                followed.pop();
            }
            Component::Normal(name) => {
                followed.push(name);
                // Reading a link fails for everything that is not one, which then stays as it is.
                let Ok(target) = fs::read_link(&followed) else {
                    continue;
                };
                if *links_left == 0 {
                    return Err(io::Error::other("its links point in circles"));
                }
                *links_left -= 1;
                followed.pop();
                followed = follow_links(&followed.join(target), links_left)?;
            }
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    Ok(followed)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    /// A link is followed in the middle of a path and where it points to nothing, and .. comes after it.
    #[test]
    fn links_are_followed_even_where_nothing_exists() {
        let folder = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(folder.path()).unwrap();
        fs::create_dir_all(root.join("real/inside")).unwrap();
        symlink("real/inside", root.join("link")).unwrap();
        symlink("missing/file", root.join("dangling")).unwrap();
        for (written, expected) in [
            ("link/new.txt", "real/inside/new.txt"),
            ("link/../new.txt", "real/new.txt"),
            ("dangling", "missing/file"),
            ("./a/../b", "b"),
        ] {
            assert_eq!(with_links_followed(&root.join(written)).unwrap(), root.join(expected), "{written}");
        }
    }

    /// Links that point at each other are an error, and not an endless loop.
    #[test]
    fn links_in_circles_are_an_error() {
        let folder = tempfile::tempdir().unwrap();
        symlink("b", folder.path().join("a")).unwrap();
        symlink("a", folder.path().join("b")).unwrap();
        assert!(with_links_followed(&folder.path().join("a")).is_err());
    }

    /// Only ~ alone or before a slash is the home folder.
    #[test]
    fn only_the_tilde_of_the_user_is_expanded() {
        let home = home_folder().unwrap();
        assert_eq!(with_home_expanded("~").unwrap(), home);
        assert_eq!(with_home_expanded("~/notes.txt").unwrap(), home.join("notes.txt"));
        assert_eq!(with_home_expanded("a~/b").unwrap(), PathBuf::from("a~/b"));
        assert!(with_home_expanded("~someone/notes.txt").is_err());
    }
}
