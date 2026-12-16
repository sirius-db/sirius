// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl TransitionEvent for WorkerQueryEvent {
    fn sequence(&self) -> u16 {
        match self {
            Self::Init { seq, .. }
            | Self::Planning { seq }
            | Self::Executing { seq }
            | Self::Finished { seq, .. } => *seq,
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
            Self::Init { .. } => matches!(next, Self::Planning { .. } | Self::Finished { .. }),
            Self::Planning { .. } => matches!(next, Self::Executing { .. } | Self::Finished { .. }),
            Self::Executing { .. } => matches!(next, Self::Finished { .. }),
            Self::Finished { .. } => false,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Init { .. } => "init",
            Self::Planning { .. } => "planning",
            Self::Executing { .. } => "executing",
            Self::Finished { .. } => "finished",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_query_transitions() {
        use WorkerQueryEvent::*;
        use quent_events::EntityRef;

        let init = Init {
            seq: 0,
            query_attempt_id: EntityRef::new(Default::default(), ()),
            worker_id: EntityRef::new(Default::default(), ()),
        };
        let planning = Planning { seq: 1 };
        let executing = Executing { seq: 2 };
        let finished = Finished {
            seq: 3,
            success: true,
        };

        assert!(init.is_initial());
        assert!(init.is_valid_next(&planning));
        assert!(!init.is_valid_next(&executing));
        assert!(planning.is_valid_next(&executing));
        assert!(executing.is_valid_next(&finished));
        assert!(finished.is_final());
        assert!(!finished.is_valid_next(&init));

        // Workers can fail before or during planning.
        assert!(init.is_valid_next(&Finished {
            seq: 1,
            success: false
        }));
        assert!(planning.is_valid_next(&Finished {
            seq: 2,
            success: false
        }));
    }
}
