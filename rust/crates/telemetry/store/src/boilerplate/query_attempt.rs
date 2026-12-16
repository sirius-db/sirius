// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl TransitionEvent for QueryAttemptEvent {
    fn sequence(&self) -> u16 {
        match self {
            Self::Created { seq, .. }
            | Self::DescribingPlan { seq }
            | Self::SharingPlan { seq }
            | Self::Executing { seq }
            | Self::Streaming { seq }
            | Self::Finished { seq, .. } => *seq,
        }
    }

    fn is_initial(&self) -> bool {
        matches!(self, Self::Created { .. })
    }

    fn is_final(&self) -> bool {
        matches!(self, Self::Finished { .. })
    }

    fn is_valid_next(&self, next: &Self) -> bool {
        use QueryAttemptEvent::*;
        match self {
            // Retries can reuse a description. Standalone executions skip plan sharing.
            Created { .. } => matches!(
                next,
                DescribingPlan { .. } | SharingPlan { .. } | Executing { .. } | Finished { .. }
            ),
            DescribingPlan { .. } => {
                matches!(
                    next,
                    SharingPlan { .. } | Executing { .. } | Finished { .. }
                )
            }
            SharingPlan { .. } => matches!(next, Executing { .. } | Finished { .. }),
            Executing { .. } => matches!(next, Streaming { .. } | Finished { .. }),
            Streaming { .. } => matches!(next, Finished { .. }),
            Finished { .. } => false,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Created { .. } => "created",
            Self::DescribingPlan { .. } => "describing_plan",
            Self::SharingPlan { .. } => "sharing_plan",
            Self::Executing { .. } => "executing",
            Self::Streaming { .. } => "streaming",
            Self::Finished { .. } => "finished",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use QueryAttemptEvent::*;
    use quent_events::EntityRef;

    #[test]
    fn query_attempt_transitions() {
        let created = Created {
            seq: 0,
            query_id: EntityRef::new(Default::default(), ()),
            execution_number: Some(4),
            attempt_number: 1,
        };
        let describing = DescribingPlan { seq: 1 };
        let sharing = SharingPlan { seq: 2 };
        let executing = Executing { seq: 3 };
        let streaming = Streaming { seq: 4 };
        let finished = Finished {
            seq: 5,
            success: true,
        };

        assert!(created.is_initial());
        assert!(created.is_valid_next(&describing));
        assert!(created.is_valid_next(&sharing));
        assert!(created.is_valid_next(&executing));
        assert!(!created.is_valid_next(&streaming));
        assert!(describing.is_valid_next(&sharing));
        assert!(describing.is_valid_next(&executing));
        assert!(sharing.is_valid_next(&executing));
        assert!(executing.is_valid_next(&streaming));
        assert!(executing.is_valid_next(&finished));
        assert!(streaming.is_valid_next(&finished));
        assert!(!streaming.is_valid_next(&executing));
        assert!(finished.is_final());
        assert!(!finished.is_valid_next(&created));

        // Failure and cancellation can end an attempt at any stage.
        for event in [created, describing, sharing, executing, streaming] {
            assert!(event.is_valid_next(&Finished {
                seq: event.sequence() + 1,
                success: false,
            }));
        }
    }
}
