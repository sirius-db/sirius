// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl TransitionEvent for QueryEvent {
    fn sequence(&self) -> u16 {
        match self {
            Self::Received { seq, .. }
            | Self::Bound { seq }
            | Self::Queued { seq }
            | Self::Running { seq }
            | Self::Finished { seq, .. } => *seq,
        }
    }

    fn is_initial(&self) -> bool {
        matches!(self, Self::Received { .. })
    }

    fn is_final(&self) -> bool {
        matches!(self, Self::Finished { .. })
    }

    fn is_valid_next(&self, next: &Self) -> bool {
        use QueryEvent::*;
        match self {
            Received { .. } => matches!(
                next,
                Bound { .. } | Queued { .. } | Running { .. } | Finished { .. }
            ),
            Bound { .. } => matches!(next, Queued { .. } | Running { .. } | Finished { .. }),
            // A catalog change can force a rebind while waiting.
            Queued { .. } => matches!(next, Bound { .. } | Running { .. } | Finished { .. }),
            // A retry queues the same logical query.
            Running { .. } => matches!(next, Queued { .. } | Finished { .. }),
            Finished { .. } => false,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Received { .. } => "received",
            Self::Bound { .. } => "bound",
            Self::Queued { .. } => "queued",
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

        let received = Received {
            seq: 0,
            instance_name: "SELECT 1".into(),
            query_group_id: EntityRef::new(Default::default(), ()),
        };
        let bound = Bound { seq: 1 };
        let queued = Queued { seq: 2 };
        let running = Running { seq: 3 };
        let finished = Finished {
            seq: 4,
            success: true,
        };

        assert!(received.is_initial());
        assert!(received.is_valid_next(&bound));
        assert!(received.is_valid_next(&queued));
        assert!(received.is_valid_next(&running));
        assert!(bound.is_valid_next(&queued));
        assert!(queued.is_valid_next(&bound));
        assert!(bound.is_valid_next(&running));
        assert!(queued.is_valid_next(&running));
        assert!(running.is_valid_next(&queued));
        assert!(running.is_valid_next(&finished));
        assert!(!running.is_valid_next(&running));
        assert!(finished.is_final());
        assert!(!finished.is_valid_next(&received));

        // Admission can fail before the query starts running.
        for event in [received, bound, queued] {
            assert!(event.is_valid_next(&Finished {
                seq: event.sequence() + 1,
                success: false,
            }));
        }
    }
}
