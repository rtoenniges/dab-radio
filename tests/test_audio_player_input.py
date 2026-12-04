"""The input of a phone in place of the live audio (`audio.player.AudioPlayer.play_input`):
read with parec from the monitor of the phone's sink, in whole frames, played with a
small reserve that builds up anew after a pause, parec started anew when it ends, and the
station given back. Without a sound card or parec: both are stand-ins."""

from __future__ import annotations

import os
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QProcess
from PyQt6.QtMultimedia import QAudio
from PyQt6.QtWidgets import QApplication

from audio import player as player_module
from audio.outputs import PHONE_INPUT
from audio.player import (
    INPUT_MAX_QUEUED_SECONDS,
    INPUT_PREBUFFER_SECONDS,
    INPUT_RETRY_FLUSHES,
    PAREC,
    SINK_BUFFER_SECONDS,
    AudioPlayer,
    parec_arguments,
)
from tests.test_audio_player import (
    BYTES_PER_SECOND,
    _FakeDecoder,
    _FakeMp2Decoder,
    _FakeSink,
    _recording,
    _superframe,
)


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


class _Signal:
    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def disconnect(self, slot) -> None:
        self.slots.remove(slot)

    def emit(self, *args) -> None:
        for slot in list(self.slots):
            slot(*args)


class _FakeParec:
    """Stands in for the `QProcess` running parec: what it writes, how it ends."""

    made: ClassVar[list[_FakeParec]] = []
    ProcessError = QProcess.ProcessError
    ExitStatus = QProcess.ExitStatus

    def __init__(self, _parent: object) -> None:
        self.program = ""
        self.arguments: list[str] = []
        self.out = b""
        self.said = b""
        self.started = False
        self.killed = False
        self.readyReadStandardOutput = _Signal()
        self.finished = _Signal()
        self.errorOccurred = _Signal()
        _FakeParec.made.append(self)

    def setProgram(self, program: str) -> None:
        self.program = program

    def setArguments(self, arguments: list[str]) -> None:
        self.arguments = arguments

    def start(self) -> None:
        self.started = True

    def readAllStandardOutput(self) -> bytes:
        data, self.out = self.out, b""
        return data

    def readAllStandardError(self) -> bytes:
        return self.said

    def kill(self) -> None:
        self.killed = True

    def waitForFinished(self, _ms: int) -> bool:
        return True

    def deleteLater(self) -> None:
        pass

    def send(self, seconds: float, value: int = 1000) -> None:
        """The phone played this much."""
        frames = int(seconds * 48_000)
        self.out += np.full(frames * 2, value, dtype=np.int16).tobytes()
        self.readyReadStandardOutput.emit()

    def end(self, said: bytes = b"Stream error: No such entity") -> None:
        self.said = said
        self.finished.emit(1, QProcess.ExitStatus.NormalExit)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(player_module, "_clock", clock)
    return clock


@pytest.fixture
def parec(monkeypatch):
    _FakeParec.made.clear()
    monkeypatch.setattr(player_module, "QProcess", _FakeParec)
    return _FakeParec.made


@pytest.fixture
def decoders(monkeypatch):
    _FakeDecoder.instances.clear()
    monkeypatch.setattr(player_module, "AacDecoder", _FakeDecoder)
    monkeypatch.setattr(player_module, "Mp2Decoder", _FakeMp2Decoder)
    return _FakeDecoder.instances


@pytest.fixture
def sinks():
    return []


@pytest.fixture
def player(monkeypatch, sinks, clock, parec):
    instance = AudioPlayer()

    def setup(_sample_rate: int, _channels: int) -> None:
        sink = _FakeSink(int(SINK_BUFFER_SECONDS * instance._bytes_per_second))
        instance._sink = sink
        instance._playing = False
        sinks.append(sink)

    monkeypatch.setattr(instance, "_setup_sink", setup)
    yield instance
    instance.stop()
    instance.play_input(None)


def _refills(player: AudioPlayer, count: int) -> None:
    for _ in range(count):
        player._flush()


def test_parec_reads_the_monitor_of_the_phones_sink():
    assert PHONE_INPUT == "dab_radio_phone.monitor"
    arguments = parec_arguments(PHONE_INPUT)
    assert "--device=dab_radio_phone.monitor" in arguments
    assert {"--format=s16le", "--rate=48000", "--channels=2"} <= set(arguments)


def test_the_phone_plays_in_place_of_the_station(player, parec, decoders, sinks):
    statuses: list[str] = []
    player.status_changed.connect(statuses.append)
    player.process_superframe(_superframe())  # the station plays
    station = decoders[-1]

    player.play_input(PHONE_INPUT)
    assert statuses[-1] == "Playing from the phone"
    assert station.closed and player._sink is None
    (process,) = parec
    assert process.started and process.program == PAREC
    assert process.arguments == parec_arguments(PHONE_INPUT)

    # The live audio is dropped undecoded meanwhile.
    player.process_superframe(_superframe(units=(b"live",)))
    assert len(decoders) == 1 and b"live" not in station.decoded

    player.play_input(PHONE_INPUT)  # asked again: the same parec
    assert len(parec) == 1


def test_the_input_plays_with_a_small_reserve_in_whole_frames(player, parec, sinks):
    levels: list[object] = []
    player.level_ready.connect(levels.append)
    player.play_input(PHONE_INPUT)
    (process,) = parec

    # A part of a frame waits for the rest.
    process.out = b"\x01\x00\x02"
    player._flush()
    assert player._input_rest == b"\x01\x00\x02" and not player._buffer
    process.out = b"\x00" + bytes(4 * 99)
    player._flush()
    assert player._input_rest == b"" and len(player._buffer) == 400

    # The sound card starts once the reserve is there: 0.15 s, not the station's 0.5 s.
    process.send(INPUT_PREBUFFER_SECONDS / 2)
    player._flush()
    assert not sinks[-1].started
    process.send(INPUT_PREBUFFER_SECONDS)
    player._flush()
    assert sinks[-1].started and levels  # the level shows the phone too

    # A backlog is capped lower than the station's.
    process.send(2.0)
    player._flush()
    assert player._queued_seconds() <= INPUT_MAX_QUEUED_SECONDS + 0.01


def test_after_a_pause_the_reserve_builds_up_anew_and_no_dropout_counts(
    player, parec, sinks, clock
):
    player.play_input(PHONE_INPUT)
    (process,) = parec
    process.send(0.3)
    player._flush()
    sink = sinks[-1]
    assert sink.started

    # The phone pauses: the sound card plays out and idles, which is no dropout.
    sink.drain(1.0)
    player._flush()
    player._on_sink_state_changed(QAudio.State.IdleState)
    assert player._underruns == 0

    # It plays again: held back until the reserve is there.
    held = sink.held
    process.send(INPUT_PREBUFFER_SECONDS / 3)
    clock.now += 2.0  # long since the sound card last took something
    player._flush()
    assert sink.held == held and player._sink is sink  # waiting, not stalled
    process.send(INPUT_PREBUFFER_SECONDS)
    player._flush()
    assert sink.held > held


def test_parec_that_ends_is_started_anew_and_one_that_cannot_start_is_not(player, parec, caplog):
    player.play_input(PHONE_INPUT)
    first = parec[-1]
    with caplog.at_level("INFO", logger="audio.player"):
        first.end()
        first_said = caplog.records[-1]
    assert first.killed and player._input is None
    assert first_said.levelname == "WARNING" and "No such entity" in first_said.getMessage()

    _refills(player, INPUT_RETRY_FLUSHES)
    second = parec[-1]
    assert len(parec) == 2 and second.started
    with caplog.at_level("INFO", logger="audio.player"):
        second.end()
    assert caplog.records[-1].levelname == "INFO"  # told once loudly

    _refills(player, INPUT_RETRY_FLUSHES)
    third = parec[-1]
    third.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
    _refills(player, 3 * INPUT_RETRY_FLUSHES)
    assert len(parec) == 3


def test_the_station_comes_back_and_stop_leaves_the_phone_playing(player, parec, decoders, sinks):
    player.play_input(PHONE_INPUT)
    (process,) = parec
    process.send(0.3)
    player._flush()

    player.stop()  # a change of station: the phone plays on
    assert player._input is process and player._sink is not None

    statuses: list[str] = []
    player.status_changed.connect(statuses.append)
    player.play_input(None)
    assert process.killed and player._sink is None and statuses[-1] == "Back to the station"
    player.process_superframe(_superframe(units=(b"live",)))
    assert decoders[-1].decoded == [b"live"]


def test_a_recording_ends_the_input_and_the_input_ends_a_recording(player, parec, decoders, sinks):
    states: list[object] = []
    player.playback_changed.connect(states.append)
    player.play_input(PHONE_INPUT)
    process = parec[-1]

    player.play(_recording(10), 0.0)
    assert process.killed and player._input_name is None and player._source is not None

    player.play_input(PHONE_INPUT)
    assert player._source is None and states[-1] is None
    assert len(parec) == 2


def test_muted_the_input_is_read_but_nothing_piles_up(player, parec, sinks):
    player.set_enabled(False)
    player.play_input(PHONE_INPUT)
    process = parec[-1]
    process.send(1.0)
    player._flush()
    assert not player._buffer and process.out == b""
    assert BYTES_PER_SECOND == player._bytes_per_second
