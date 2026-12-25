//! Print the resource tree of one YAML-schema telemetry context.

use quent_analyzer::{
    context::ContextSet,
    event::{CombinedEventLoader, filesystem::Loader},
};
use quent_query_engine_analyzer::ui::UiAnalyzer;
use quent_query_engine_ui::EntityRef;
use quent_ui::resource::ResourceTree;
use sirius_telemetry_analyzer::{
    SiriusUiAnalyzer,
    schema::{Sirius, SiriusEvent},
};
use uuid::Uuid;

fn print_node(node: &ResourceTree<EntityRef>, depth: usize) {
    let indent = "  ".repeat(depth);
    match node {
        ResourceTree::Resource(id) => println!("{indent}{id:?}"),
        ResourceTree::ResourceGroup(group) => {
            println!("{indent}{:?}", group.id);
            for child in &group.children {
                print_node(child, depth + 1);
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: print_resource_tree <context_dir>")?;
    let dir = std::path::Path::new(&dir);
    let context_id: Uuid = dir
        .file_name()
        .ok_or("missing context id")?
        .to_str()
        .ok_or("invalid context id")?
        .parse()?;
    let root = dir.parent().ok_or("missing context root")?;
    let events = Loader::<Sirius>::try_new(root, ContextSet::one(context_id))?
        .combined_events()?
        .collect::<Result<Vec<_>, _>>()?;
    let engine_id = events
        .iter()
        .find_map(|event| matches!(event.data, SiriusEvent::Engine(_)).then_some(event.id))
        .ok_or("missing engine event")?;
    let analyzer = SiriusUiAnalyzer::try_new(engine_id, events.into_iter())?;
    let tree = analyzer.model.resource_tree()?;
    print_node(&tree, 0);
    Ok(())
}
