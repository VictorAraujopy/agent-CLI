//! The file of the history: created once, readable only by the user, and opened for each unit of work.

use std::ffi::{c_char, c_int};
use std::fs::{DirBuilder, OpenOptions};
use std::mem::transmute;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;
use std::ptr::{null, null_mut};

use rusqlite::ffi::{SQLITE_OK, sqlite3, sqlite3_api_routines};
use rusqlite::{Connection, Transaction, TransactionBehavior};

use crate::AppResult;

/// Create the file, its folder and its tables when they are missing; only the user can read the conversations.
pub fn create_database(database_file: &Path) -> AppResult<()> {
    if let Some(folder) = database_file.parent() {
        DirBuilder::new().recursive(true).mode(0o700).create(folder)?;
    }
    OpenOptions::new().append(true).create(true).mode(0o600).open(database_file)?;
    in_a_transaction(database_file, |transaction| {
        transaction.execute_batch(include_str!("schema.sql"))?;
        Ok(())
    })
}

/// Open the database for one unit of work, saved whole at its end or not at all on an error, and close it.
pub fn in_a_transaction<T>(database_file: &Path, work: impl FnOnce(&Transaction) -> AppResult<T>) -> AppResult<T> {
    let mut connection = Connection::open(database_file)?;
    // Immediate waits here for its turn: a write that comes after a read fails at once if another session is writing.
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // Dropped before the commit, which an error in the work leads to, a transaction undoes what it did.
    let result = work(&transaction)?;
    transaction.commit()?;
    Ok(result)
}

/// Teach the connection to compare vectors, with the functions of sqlite-vec.
#[expect(unsafe_code, reason = "sqlite-vec is written in C, and is only reached through the raw connection")]
pub fn load_vector_functions(connection: &Connection) -> AppResult<()> {
    /// The form every extension of SQLite has; the crate of sqlite-vec declares its own without the arguments.
    type LoadExtension = unsafe extern "C" fn(*mut sqlite3, *mut *mut c_char, *const sqlite3_api_routines) -> c_int;
    // SAFETY: sqlite3_vec_init has that form in its C source. The connection is open, no error text is asked for, and
    // the third argument is not used by an extension compiled together with SQLite, as this one is.
    let code = unsafe {
        let load = transmute::<*const (), LoadExtension>(sqlite_vec::sqlite3_vec_init as *const ());
        load(connection.handle(), null_mut(), null())
    };
    if code != SQLITE_OK {
        return Err(format!("sqlite-vec could not be loaded: SQLite error {code}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::thread;
    use std::time::Duration;

    use super::*;

    const ONE_CONVERSATION: &str = "INSERT INTO conversations VALUES (1, '/folder', 'title', 'then', 'then', 0)";

    /// Return how many conversations the file holds.
    fn conversations_in(database_file: &Path) -> i64 {
        in_a_transaction(database_file, |transaction| {
            Ok(transaction.query_row("SELECT COUNT(*) FROM conversations", [], |row| row.get(0))?)
        })
        .unwrap()
    }

    /// The conversations are private: only the user opens the folder and reads the file.
    #[test]
    fn file_and_folder_are_created_only_for_the_user() {
        let folder = tempfile::tempdir().unwrap();
        let database_file = folder.path().join(".agent-cli/history.db");
        create_database(&database_file).unwrap();
        let permissions_of = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(permissions_of(&database_file), 0o600);
        assert_eq!(permissions_of(database_file.parent().unwrap()), 0o700);
    }

    /// An error in the middle of a unit of work undoes it, and creating a database that exists keeps what it holds.
    #[test]
    fn only_a_unit_of_work_that_ends_is_saved() {
        let folder = tempfile::tempdir().unwrap();
        let database_file = folder.path().join("history.db");
        create_database(&database_file).unwrap();
        let failed: AppResult<()> = in_a_transaction(&database_file, |transaction| {
            transaction.execute(ONE_CONVERSATION, [])?;
            Err("failed halfway".into())
        });
        assert_eq!(failed.unwrap_err().to_string(), "failed halfway");
        assert_eq!(conversations_in(&database_file), 0);
        in_a_transaction(&database_file, |transaction| Ok(transaction.execute(ONE_CONVERSATION, [])?)).unwrap();
        create_database(&database_file).unwrap();
        assert_eq!(conversations_in(&database_file), 1);
    }

    /// Two sessions may save at the same moment: the second one waits for the first, and loses nothing.
    #[test]
    fn unit_of_work_waits_for_another_session_that_writes() {
        let folder = tempfile::tempdir().unwrap();
        let database_file = folder.path().join("history.db");
        create_database(&database_file).unwrap();
        let other_session = Connection::open(&database_file).unwrap();
        other_session.execute_batch("BEGIN IMMEDIATE").unwrap();
        let end_of_the_other = thread::spawn(move || {
            thread::sleep(Duration::from_millis(100));
            other_session.execute_batch("COMMIT").unwrap();
        });
        in_a_transaction(&database_file, |transaction| {
            transaction.query_row("SELECT COUNT(*) FROM conversations", [], |_| Ok(()))?;
            Ok(transaction.execute(ONE_CONVERSATION, [])?)
        })
        .unwrap();
        end_of_the_other.join().unwrap();
        assert_eq!(conversations_in(&database_file), 1);
    }

    /// Only the connection of the search compares vectors, and no connection loads an extension a query asks for.
    #[test]
    fn vectors_are_compared_only_where_the_functions_were_loaded() {
        let connection = Connection::open_in_memory().unwrap();
        let compare = "SELECT vec_distance_cosine('[1, 0]', '[0, 1]')";
        assert!(connection.query_row(compare, [], |row| row.get::<_, f64>(0)).is_err());
        load_vector_functions(&connection).unwrap();
        assert_eq!(connection.query_row(compare, [], |row| row.get::<_, f64>(0)).unwrap(), 1.0);
        let load = connection.query_row("SELECT load_extension('anything')", [], |_| Ok(()));
        assert!(load.unwrap_err().to_string().contains("not authorized"));
    }
}
