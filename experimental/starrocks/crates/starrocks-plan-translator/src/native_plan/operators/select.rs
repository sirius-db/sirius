//! SELECT preserves its child's column bindings. Translate its conjuncts into filters over that input.
use starrocks_thrift::plan_nodes::TPlanNode;

use super::{ConvertOperator, ConvertedRelation, Result};

pub(super) struct Select {
    pub(super) input: ConvertedRelation,
}

impl ConvertOperator for Select {
    const CHILDREN: i32 = 1;

    fn build(self, node: &TPlanNode) -> Result<ConvertedRelation> {
        self.input.apply_conjuncts(node)
    }
}
