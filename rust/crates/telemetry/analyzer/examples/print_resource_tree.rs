//! Print the resource tree of one YAML-schema telemetry context.

use quent_analyzer::{Entity, resource::tree::ResourceTreeNode};
use quent_query_engine_analyzer::{
    QueryEngineModel,
    ui::{QuentViewer, UiAnalyzer},
};
use sirius_telemetry_analyzer::{SiriusUiAnalyzer, Viewer};

fn print_node(node: &ResourceTreeNode, depth: usize) {
    println!(
        "{}{}{}",
        "  ".repeat(depth),
        if node.is_resource { "<" } else { "[" },
        node.entity_id
    );
    for child in &node.children {
        print_node(child, depth + 1);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .ok_or("usage: print_resource_tree <context_dir>")?;
    let dir = std::path::Path::new(&dir);
    let root_id = Viewer::context_inventory(dir)?
        .analysis_target_ids
        .into_iter()
        .next()
        .ok_or("missing gateway or engine")?;
    let analyzer = SiriusUiAnalyzer::try_new(root_id, Viewer::import_events(dir)?)?;
    let tree = ResourceTreeNode::try_new(&analyzer.model)?;
    println!("root {}", analyzer.model.engine()?.id());
    print_node(&tree, 0);
    Ok(())
}
