//! The models a session can use: the catalog opens the one chosen and closes the one it replaces.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::AppResult;
use crate::inference::model::Model;

/// What opens a model: it starts a server, or asks OpenRouter about the model.
pub type OpenModel = Box<dyn Fn() -> AppResult<Arc<dyn Model>> + Send + Sync>;

/// The models available to a session, by name, in the order they were configured, and the one in use.
pub struct Catalog {
    how_to_open: Vec<(String, OpenModel)>,
    /// None until the first model is opened.
    in_use: Mutex<Option<ModelInUse>>,
    /// The thinking chosen for each model, for when it is opened again.
    thinking_chosen: Mutex<HashMap<String, String>>,
}

/// The model the conversation talks to now.
#[derive(Clone)]
struct ModelInUse {
    name: String,
    model: Arc<dyn Model>,
}

impl Catalog {
    /// Keep, for the name of each model, what opens it, with no model in use yet.
    pub fn new(how_to_open: Vec<(String, OpenModel)>) -> Catalog {
        Catalog { how_to_open, in_use: Mutex::new(None), thinking_chosen: Mutex::new(HashMap::new()) }
    }

    /// Return the names of the models available, in the order they were configured.
    pub fn names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for (name, _) in &self.how_to_open {
            names.push(name.clone());
        }
        names
    }

    /// Return the name of the model in use, or None before the first one was opened.
    pub fn name_in_use(&self) -> Option<String> {
        let in_use = self.in_use.lock();
        in_use.as_ref().map(|in_use| in_use.name.clone())
    }

    /// Return the model in use; asking before the first one was opened is an error.
    pub fn model_in_use(&self) -> AppResult<Arc<dyn Model>> {
        match self.in_use.lock().as_ref() {
            Some(in_use) => Ok(in_use.model.clone()),
            None => Err("no model was opened yet".into()),
        }
    }

    /// Open the named model and put it in use, closing the one that was; a failure leaves that one in use. The model
    /// in use can be opened again, for when its server broke.
    pub fn open(&self, name: &str) -> AppResult<()> {
        let Some((_, open_model)) = self.how_to_open.iter().find(|(available, _)| available == name) else {
            return Err(format!("no such model: {name}").into());
        };
        if self.name_in_use().as_deref() == Some(name) {
            // Before and not after, as the memory may not hold two of it. If it does not open again it stays in use,
            // closed, and says so when it is asked to reply.
            self.model_in_use()?.close();
        }
        let model = open_model()?;
        if let Some(option) = self.thinking_chosen.lock().get(name) {
            model.set_thinking(option);
        }
        let name = name.to_string();
        let replaced = self.in_use.lock().replace(ModelInUse { name, model });
        if let Some(replaced) = replaced {
            replaced.model.close();
        }
        Ok(())
    }

    /// Close the model in use, if one was opened, leaving the session with none.
    pub fn close(&self) {
        let closed = self.in_use.lock().take();
        if let Some(closed) = closed {
            closed.model.close();
        }
    }

    /// Choose the thinking of the model in use, and remember it for when that model is opened again.
    pub fn set_thinking(&self, option: &str) -> AppResult<()> {
        self.model_in_use()?.set_thinking(option);
        if let Some(name) = self.name_in_use() {
            self.thinking_chosen.lock().insert(name, option.to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::ScriptedModel;

    /// Return what opens a model that already exists.
    fn opens(model: &Arc<ScriptedModel>) -> OpenModel {
        let model = model.clone();
        Box::new(move || Ok(model.clone()))
    }

    /// Return a new model that says nothing.
    fn model() -> Arc<ScriptedModel> {
        Arc::new(ScriptedModel::saying(&[]))
    }

    /// The names keep their order, and no model is in use until one is opened.
    #[test]
    fn catalog_starts_with_no_model_in_use() {
        let catalog = Catalog::new(vec![("local".into(), opens(&model())), ("author/model".into(), opens(&model()))]);
        assert_eq!(catalog.names(), ["local", "author/model"]);
        assert_eq!(catalog.name_in_use(), None);
        assert_eq!(catalog.model_in_use().err().unwrap().to_string(), "no model was opened yet");
        catalog.close();
    }

    /// Opening a model closes the one it replaces, and closing the catalog closes the one in use.
    #[test]
    fn opened_model_replaces_the_one_in_use() {
        let (first, second) = (model(), model());
        let catalog = Catalog::new(vec![("first".into(), opens(&first)), ("second".into(), opens(&second))]);
        catalog.open("first").unwrap();
        assert_eq!(*first.times_closed.lock(), 0);
        catalog.open("second").unwrap();
        assert_eq!((*first.times_closed.lock(), *second.times_closed.lock()), (1, 0));
        assert_eq!(catalog.name_in_use().unwrap(), "second");
        catalog.close();
        assert_eq!((*second.times_closed.lock(), catalog.name_in_use()), (1, None));
    }

    /// A model that cannot be opened closes nothing and changes nothing.
    #[test]
    fn failure_to_open_leaves_the_model_in_use() {
        let first = model();
        let fails: OpenModel = Box::new(|| Err("the server did not answer".into()));
        let catalog = Catalog::new(vec![("first".into(), opens(&first)), ("second".into(), fails)]);
        catalog.open("first").unwrap();
        assert_eq!(catalog.open("second").unwrap_err().to_string(), "the server did not answer");
        assert_eq!((catalog.name_in_use().unwrap(), *first.times_closed.lock()), ("first".to_string(), 0));
    }

    /// The model in use is closed before it is opened again, and stays in use when that fails.
    #[test]
    fn model_in_use_is_closed_before_it_is_opened_again() {
        let (first, second) = (model(), model());
        let (closed, in_order) = (first.clone(), Mutex::new(vec![second.clone(), first.clone()]));
        let open_model: OpenModel = Box::new(move || match in_order.lock().pop() {
            Some(next) if Arc::ptr_eq(&next, &closed) => Ok(next),
            Some(next) if *closed.times_closed.lock() == 1 => Ok(next),
            Some(_) => Err("the first one is still open".into()),
            None => Err("the server did not answer".into()),
        });
        let catalog = Catalog::new(vec![("local".into(), open_model)]);
        catalog.open("local").unwrap();
        catalog.open("local").unwrap();
        assert_eq!(*second.times_closed.lock(), 0);
        assert_eq!(catalog.open("local").unwrap_err().to_string(), "the server did not answer");
        assert_eq!((catalog.name_in_use().as_deref(), *second.times_closed.lock()), (Some("local"), 1));
    }

    /// Each model gets back its own choice when it is opened again; one never chosen for starts as it starts.
    #[test]
    fn thinking_chosen_is_given_back_when_the_model_is_opened_again() {
        let new: fn() -> OpenModel = || Box::new(|| Ok(model()));
        let catalog = Catalog::new(vec![("first".into(), new()), ("second".into(), new())]);
        catalog.open("first").unwrap();
        catalog.set_thinking("off").unwrap();
        catalog.open("second").unwrap();
        assert_eq!(catalog.model_in_use().unwrap().thinking(), "on");
        catalog.open("first").unwrap();
        assert_eq!(catalog.model_in_use().unwrap().thinking(), "off");
    }
}
