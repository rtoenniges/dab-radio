"""The input of a phone in place of the live audio (`audio.player.AudioPlayer.play_input`):
looked for until it appears, read in whole frames, played with a small reserve that
builds up anew after a pause, opened anew when it went quiet, and given back to the
station. Without a sound card or an input of the system: both are stand-ins."""

from __future__ import annotations

import os
from typing import ClassVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtMultimedia import QAudio
from PyQt6.QtWidgets import QApplication

from audio import player as player_module
from audio.player import (
    INPUT_MAX_QUEUED_SECONDS,
    INPUT_PREBUFFER_SECONDS,
    INPUT_SEARCH_FLUSHES,
    INPUT_STALL_SECONDS,
    SINK_BUFFER_SECONDS,
    AudioPlayer,
)
from tests.test_audio_player import (
    BYTES_PER_SECOND,
    _Connectable,
    _FakeDecoder,
    _FakeMp2Decoder,
    _FakeSink,
    _recording,
    _superframe,
)

PREFIX = "bluez_input.AC_3E_B1_23_C8_96."


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Device:
    """Stands in for a `QAudioDevice` of an input."""

    def __init__(self, name: str) -> None:
        self.name = name

    def id(self) -> bytes:
        return self.name.encode()

    def description(self) -> str:
        return "Pixel 7"


class _Reading:
    """What `QAudioSource.start` returns: the bytes the input has gathered, unbuffered as
    Qt opens it, so that `readAll` gives nothing (it reads in chunks of the size of the
    buffer, none) and only `read` with a size takes the audio."""

    def __init__(self) -> None:
        self.data = b""
        self.readyRead = _Connectable()
        self.reads: list[int] = []

    def readAll(self) -> bytes:
        return b""

    def read(self, size: int) -> bytes:
        self.reads.append(size)
        data, self.data = self.data[:size], self.data[size:]
        return data


class _FakeSource:
    """Stands in for `QAudioSource`."""

    made: ClassVar[list[_FakeSource]] = []

    def __init__(self, device: _Device, audio_format: object, _parent: object) -> None:
        self.device = device
        self.format = audio_format
        self.reading = _Reading()
        self.stateChanged = _Connectable()
        self.stopped = False
        self.failure = QAudio.Error.NoError
        _FakeSource.made.append(self)

    def setBufferSize(self, size: int) -> None:
        self.buffer_size = size

    def start(self) -> _Reading:
        return self.reading

    def stop(self) -> None:
        self.stopped = True

    def deleteLater(self) -> None:
        pass

    def error(self) -> QAudio.Error:
        return self.failure

    def bytesAvailable(self) -> int:
        return len(self.reading.data)

    def send(self, seconds: float, value: int = 1000) -> None:
        """The phone sent this much audio."""
        frames = int(seconds * 48_000)
        self.reading.data += np.full(frames * 2, value, dtype=np.int16).tobytes()


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(player_module, "_clock", clock)
    return clock


@pytest.fixture
def inputs(monkeypatch):
    """The inputs of the system, empty until the phone sends."""
    devices: list[_Device] = []
    _FakeSource.made.clear()
    monkeypatch.setattr(player_module, "_audio_inputs", lambda: list(devices))
    monkeypatch.setattr(player_module, "QAudioSource", _FakeSource)
    return devices


@pytest.fixture
def decoders(monkeypatch):
    _FakeDecoder.instances.clear()
    monkeypatch.setattr(player_module, "AacDecoder", _FakeDecoder)
    monkeypatch.setattr(player_module, "Mp2Decoder", _FakeMp2Decoder)
    return _FakeDecoder.instances


@pytest.fixture
def sinks(monkeypatch):
    return []


@pytest.fixture
def player(monkeypatch, sinks, clock):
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


def test_the_input_is_looked_for_until_the_phone_sends(player, inputs, decoders, sinks):
    statuses: list[str] = []
    player.status_changed.connect(statuses.append)
    player.process_superframe(_superframe())  # the station plays
    station = decoders[-1]

    player.play_input(PREFIX)
    assert statuses[-1] == "Playing from the phone"
    assert station.closed and player._sink is None
    assert _FakeSource.made == []  # not there yet

    # The live audio is dropped undecoded meanwhile.
    player.process_superframe(_superframe(units=(b"live",)))
    assert len(decoders) == 1 and b"live" not in station.decoded

    inputs.append(_Device("bluez_input.12_34.2"))  # another phone's
    inputs.append(_Device(PREFIX + "2"))
    _refills(player, INPUT_SEARCH_FLUSHES)
    (source,) = _FakeSource.made
    assert source.device.name == PREFIX + "2"
    assert source.format.sampleRate() == 48_000 and source.format.channelCount() == 2


def test_the_input_plays_with_a_small_reserve_in_whole_frames(player, inputs, sinks, clock):
    inputs.append(_Device(PREFIX + "2"))
    levels: list[object] = []
    player.level_ready.connect(levels.append)
    player.play_input(PREFIX)
    (source,) = _FakeSource.made

    # A part of a frame waits for the rest.
    source.reading.data = b"\x01\x00\x02"
    player._flush()
    assert player._input_rest == b"\x01\x00\x02" and not player._buffer

    source.reading.data = b"\x00" + np.zeros(4 * 99, dtype=np.uint8).tobytes()
    player._flush()
    assert player._input_rest == b"" and len(player._buffer) == 400

    # The sound card starts once the reserve is there: 0.15 s, not the station's 0.5 s.
    source.send(INPUT_PREBUFFER_SECONDS / 2)
    player._flush()
    assert not sinks[-1].started
    source.send(INPUT_PREBUFFER_SECONDS)
    player._flush()
    assert sinks[-1].started and levels  # the level shows the phone too

    # A backlog is capped lower than the station's.
    source.send(2.0)
    player._flush()
    assert player._queued_seconds() <= INPUT_MAX_QUEUED_SECONDS + 0.01


def test_after_a_pause_the_reserve_builds_up_anew_and_no_dropout_counts(
    player, inputs, sinks, clock
):
    inputs.append(_Device(PREFIX + "2"))
    player.play_input(PREFIX)
    (source,) = _FakeSource.made
    source.send(0.3)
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
    source.send(INPUT_PREBUFFER_SECONDS / 3)
    clock.now += 2.0  # long since the sound card last took something
    player._flush()
    assert sink.held == held and player._sink is sink  # waiting, not stalled
    source.send(INPUT_PREBUFFER_SECONDS)
    player._flush()
    assert sink.held > held


def test_an_input_gone_quiet_or_failed_is_opened_anew(player, inputs, clock):
    inputs.append(_Device(PREFIX + "2"))
    player.play_input(PREFIX)
    (first,) = _FakeSource.made

    player.play_input(PREFIX)  # asked again while it delivers: kept
    assert len(_FakeSource.made) == 1

    clock.now += INPUT_STALL_SECONDS
    player.play_input(PREFIX)  # the phone started anew: a new input
    assert first.stopped and len(_FakeSource.made) == 2

    second = _FakeSource.made[-1]
    second.failure = QAudio.Error.IOError
    player._on_input_state_changed(QAudio.State.StoppedState)
    assert second.stopped and player._input is None
    _refills(player, INPUT_SEARCH_FLUSHES)
    assert len(_FakeSource.made) == 3


def test_the_station_comes_back_and_stop_leaves_the_phone_playing(player, inputs, decoders, sinks):
    inputs.append(_Device(PREFIX + "2"))
    player.play_input(PREFIX)
    (source,) = _FakeSource.made
    source.send(0.3)
    player._flush()

    player.stop()  # a change of station: the phone plays on
    assert player._input is not None and player._sink is not None

    statuses: list[str] = []
    player.status_changed.connect(statuses.append)
    player.play_input(None)
    assert source.stopped and player._sink is None and statuses[-1] == "Back to the station"
    player.process_superframe(_superframe(units=(b"live",)))
    assert decoders[-1].decoded == [b"live"]


def test_a_recording_ends_the_input_and_the_input_ends_a_recording(player, inputs, decoders, sinks):
    states: list[object] = []
    player.playback_changed.connect(states.append)
    inputs.append(_Device(PREFIX + "2"))
    player.play_input(PREFIX)
    source = _FakeSource.made[-1]

    player.play(_recording(10), 0.0)
    assert source.stopped and player._input_prefix is None and player._source is not None

    player.play_input(PREFIX)
    assert player._source is None and states[-1] is None
    assert len(_FakeSource.made) == 2


def test_muted_the_input_is_read_but_nothing_piles_up(player, inputs, sinks):
    inputs.append(_Device(PREFIX + "2"))
    player.set_enabled(False)
    player.play_input(PREFIX)
    source = _FakeSource.made[-1]
    source.send(1.0)
    player._flush()
    assert not player._buffer and source.reading.data == b""
    assert BYTES_PER_SECOND == player._bytes_per_second
