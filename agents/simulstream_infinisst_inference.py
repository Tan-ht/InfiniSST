"""InfiniSST-specific SimulStream offline inference runner.

SimulStream's stock MessageProcessor processes the final buffered audio as a
normal chunk and then calls ``end_of_stream`` separately. InfiniSST's SimulEval
agent expects the final audio chunk itself to carry ``finished=True``. This
runner keeps SimulStream's config, wav loading, and metrics format, but controls
that final-chunk call explicitly.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from types import SimpleNamespace
from typing import Optional

import librosa
import numpy as np
import simulstream
from simulstream.client.wav_reader_client import load_wav_file_list, read_wav_file
from simulstream.config import yaml_config
from simulstream.metrics.logger import METRICS_LOGGER, setup_metrics_logger
from simulstream.server.speech_processors import SAMPLE_RATE, build_speech_processor

LOGGER = logging.getLogger("agents.simulstream_infinisst_inference")
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)


def _to_float32_16k(data: np.ndarray, sample_rate: int) -> np.ndarray:
    waveform = data.astype(np.float32) / 2**15
    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return waveform


def _log_output(client_id: int, processed_seconds: float, start_time: float, output) -> None:
    METRICS_LOGGER.info(
        json.dumps(
            {
                "id": client_id,
                "total_audio_processed": processed_seconds,
                "computation_time": time.time() - start_time,
                "generated_tokens": output.new_tokens,
                "deleted_tokens": output.deleted_tokens,
            }
        )
    )


def _process_audio(client_id: int, speech_processor, sample_rate: int, data: np.ndarray) -> None:
    waveform = _to_float32_16k(data, sample_rate)
    samples_per_chunk = int(SAMPLE_RATE * speech_processor.speech_chunk_size)
    if samples_per_chunk <= 0:
        raise ValueError(f"Invalid speech_chunk_size: {speech_processor.speech_chunk_size}")

    for start in range(0, len(waveform), samples_per_chunk):
        end = min(start + samples_per_chunk, len(waveform))
        chunk = waveform[start:end]
        finished = end >= len(waveform)
        processed_seconds = end / SAMPLE_RATE
        start_time = time.time()
        output = speech_processor.process_chunk(chunk, finished=finished)
        _log_output(client_id, processed_seconds, start_time, output)


def run_inference(speech_processor, wav_file_list, tgt_lang: Optional[str], src_lang: Optional[str]):
    for i, wav_file in enumerate(wav_file_list):
        LOGGER.info("Streaming: %s", wav_file)
        sample_rate, data = read_wav_file(wav_file)
        if tgt_lang is not None:
            speech_processor.set_target_language(tgt_lang)
        if src_lang is not None:
            speech_processor.set_source_language(src_lang)
        METRICS_LOGGER.info(json.dumps({"id": i, "metadata": {"wav_name": wav_file}}))
        _process_audio(i, speech_processor, sample_rate, data)
        speech_processor.clear()
    LOGGER.info("All %d files sent.", len(wav_file_list))


def main(args: argparse.Namespace) -> None:
    setup_metrics_logger(SimpleNamespace(enabled=True, filename=args.metrics_log_file))
    LOGGER.info("Simulstream version: %s", simulstream.__version__)
    LOGGER.info("Loading speech processor from %s", args.speech_processor_config)
    speech_processor_config = yaml_config(args.speech_processor_config)
    LOGGER.info("Using as speech processor: %s", speech_processor_config.type)
    start_time = time.time()
    speech_processor = build_speech_processor(speech_processor_config)
    loading_time = time.time() - start_time
    LOGGER.info("Loaded speech processor in %.3f seconds", loading_time)
    METRICS_LOGGER.info(json.dumps({"model_loading_time": loading_time}))
    wav_files = load_wav_file_list(args.wav_list_file)
    run_inference(speech_processor, wav_files, args.tgt_lang, args.src_lang)


def cli_main() -> None:
    parser = argparse.ArgumentParser("infinisst_simulstream_inference")
    parser.add_argument("--speech-processor-config", required=True)
    parser.add_argument("--wav-list-file", required=True)
    parser.add_argument("--tgt-lang", default=None)
    parser.add_argument("--src-lang", default=None)
    parser.add_argument("--metrics-log-file", default="metrics.jsonl")
    main(parser.parse_args())


if __name__ == "__main__":
    cli_main()
