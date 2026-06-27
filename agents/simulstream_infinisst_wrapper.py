"""SimulStream wrapper for InfiniSST's SimulEval agent.

This keeps the original InfiniSST agent untouched while adapting SimulStream's
end-of-stream behavior to InfiniSST's streaming speech cache.
"""

from simulstream.server.speech_processors.incremental_output import IncrementalOutput
from simulstream.server.speech_processors.simuleval_wrapper import SimulEvalWrapper


class InfiniSSTSimulStreamWrapper(SimulEvalWrapper):
    """Avoid an extra empty-audio policy call at SimulStream end of stream."""

    def end_of_stream(self) -> IncrementalOutput:
        states = self.simuleval_agent.states
        states.source_finished = True

        if getattr(states, "src_len", 0) >= len(states.source):
            return IncrementalOutput(
                new_tokens=[],
                new_string="",
                deleted_tokens=[],
                deleted_string="",
            )

        return super().end_of_stream()
