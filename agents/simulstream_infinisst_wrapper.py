"""SimulStream adapter for InfiniSST's SimulEval agent.

The adapter keeps the original InfiniSST agent untouched while exposing a
finished-aware chunk method used by the local InfiniSST SimulStream runner.
"""

from __future__ import annotations

from typing import List

import numpy as np
from simuleval.data.segments import SpeechSegment
from simulstream.server.speech_processors import SAMPLE_RATE
from simulstream.server.speech_processors.incremental_output import IncrementalOutput
from simulstream.server.speech_processors.simuleval_wrapper import SimulEvalWrapper


class InfiniSSTSimulStreamWrapper(SimulEvalWrapper):
    """Run InfiniSST with explicit final-chunk source_finished semantics."""

    def process_chunk(
        self,
        waveform: np.float32,
        finished: bool = False,
    ) -> IncrementalOutput:
        source_segment = SpeechSegment(
            index=0,
            content=waveform.tolist(),
            sample_rate=SAMPLE_RATE,
            finished=finished,
            tgt_lang=self.simuleval_agent.tgt_lang,
        )
        self.simuleval_agent.states.update_source(source_segment)
        action = self.simuleval_agent.policy(self.simuleval_agent.states)
        prediction = self._process_action(action)
        return self._build_incremental_outputs(prediction)

    def end_of_stream(self) -> IncrementalOutput:
        return IncrementalOutput(
            new_tokens=[],
            new_string="",
            deleted_tokens=[],
            deleted_string="",
        )

    def tokens_to_string(self, tokens: List[str]) -> str:
        return self.detokenizer(tokens)
