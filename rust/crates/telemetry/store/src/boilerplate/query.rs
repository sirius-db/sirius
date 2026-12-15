// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl TransitionEvent for QueryEvent {
    fn sequence(&self) -> u16 {
        match self {
            Self::Init { seq, .. } | Self::Running { seq } | Self::Finished { seq, .. } => *seq,
        }
    }

    fn is_initial(&self) -> bool {
        matches!(self, Self::Init { .. })
    }

    fn is_final(&self) -> bool {
        matches!(self, Self::Finished { .. })
    }

    fn is_valid_next(&self, next: &Self) -> bool {
        match self {
            Self::Init { .. } => matches!(next, Self::Running { .. } | Self::Finished { .. }),
            Self::Running { .. } => matches!(next, Self::Finished { .. }),
            Self::Finished { .. } => false,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Init { .. } => "init",
            Self::Running { .. } => "running",
            Self::Finished { .. } => "finished",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_transitions() {
        use QueryEvent::*;
        use quent_events::EntityRef;

        let init = Init {
            seq: 0,
            instance_name: "SELECT 1".into(),
            query_group_id: EntityRef::new(Default::default(), ()),
        };
        let running = Running { seq: 1 };
        let finished = Finished {
            seq: 2,
            success: true,
        };

        assert!(init.is_initial());
        assert!(init.is_valid_next(&running));
        assert!(running.is_valid_next(&finished));
        assert!(!running.is_valid_next(&running));
        assert!(finished.is_final());
        assert!(!finished.is_valid_next(&init));

        // Admission can fail before the query starts running.
        assert!(init.is_valid_next(&Finished {
            seq: 1,
            success: false
        }));
    }
}
