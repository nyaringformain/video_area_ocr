from __future__ import annotations

import unittest

from adaptive_sampler_experiment import (
    FrameScore,
    evaluate_selection,
    select_event_frames,
)


class EventSamplerTest(unittest.TestCase):
    def test_trigger_confirmation_and_heartbeat_are_deduplicated(self) -> None:
        scores = [
            FrameScore(timestamp=index / 10, mean_difference=value, edge_difference=value)
            for index, value in enumerate([0.0, 0.9, 0.8, 0.0, 0.0, 0.0, 0.9, 0.0])
        ]

        selected = select_event_frames(
            scores,
            feature="mean_difference",
            threshold=0.5,
            confirm_delay_seconds=0.3,
            cooldown_seconds=0.3,
            heartbeat_seconds=0.5,
        )

        self.assertEqual([item.timestamp for item in selected], [0.0, 0.1, 0.4, 0.6])
        self.assertEqual(selected[0].reasons, ("heartbeat",))
        self.assertEqual(selected[2].reasons, ("confirm",))
        self.assertEqual(selected[3].reasons, ("trigger",))

    def test_evaluation_separates_trigger_and_selected_recall(self) -> None:
        scores = [
            FrameScore(timestamp=index / 10, mean_difference=value, edge_difference=value)
            for index, value in enumerate([0.0, 0.0, 0.9, 0.0, 0.0, 0.0])
        ]
        selected = select_event_frames(
            scores,
            feature="mean_difference",
            threshold=0.5,
            confirm_delay_seconds=0.2,
            cooldown_seconds=0.3,
            heartbeat_seconds=10.0,
        )
        events = [
            {"timestamp": 0.2, "has_text": True, "has_emote": False},
            {"timestamp": 0.4, "has_text": False, "has_emote": True},
        ]

        metrics = evaluate_selection(
            selected,
            events,
            duration_seconds=1.0,
            probe_fps=10.0,
            before_seconds=0.0,
            after_seconds=0.05,
        )

        self.assertEqual(metrics["trigger_event_recall"], 0.5)
        self.assertEqual(metrics["selected_event_recall"], 1.0)
        self.assertEqual(metrics["trigger_text_event_recall"], 1.0)
        self.assertEqual(metrics["trigger_emote_event_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
