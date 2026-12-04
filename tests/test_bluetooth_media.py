"""What a phone plays to the radio (`net.bluetooth_media`): codec names, the player's
state and position, and the manager following player and stream on a BlueZ that answers
from a table (`tests.fake_bluez`)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication

from net import bluetooth
from net.bluetooth import DEVICE, MEDIA_TRANSPORT, BluetoothManager
from net.bluetooth_media import (
    MEDIA_PLAYER,
    PAUSED,
    PLAYING,
    PhonePlayer,
    codec_name,
    player_from_properties,
    stream_from_properties,
    update_player,
)
from tests.fake_bluez import PHONE, PHONE_PLAYER, SONY, TRACKS, FakeBus


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(bluetooth, "_clock", clock)
    return clock


@pytest.fixture
def bus():
    return FakeBus()


@pytest.fixture
def manager(bus, clock):
    manager = BluetoothManager(bus=bus)
    manager.start()
    return manager


class _Recorder:
    def __init__(self, signal) -> None:
        self.calls: list[tuple] = []
        signal.connect(lambda *args: self.calls.append(args))


# --- Parsing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec, configuration, name",
    [
        (0, b"\x21\x15\x02\x35", "SBC"),
        (2, b"\x80\x01\x04\x84\xe2\x00", "AAC"),
        (255, bytes([0x4F, 0, 0, 0, 0x01, 0, 0x22]), "aptX"),
        (255, bytes([0xD7, 0, 0, 0, 0x24, 0, 0x12, 0, 0, 0, 0]), "aptX HD"),
        (255, [0x2D, 0x01, 0, 0, 0xAA, 0, 0x3C, 3], "LDAC"),  # as a list, like the fake
        (255, bytes([1, 2, 3, 4, 5, 6]), ""),
        (255, b"\x4f", ""),
        (9, b"", ""),
        (None, None, ""),
    ],
)
def test_codecs_are_named_by_their_byte_and_vendor(codec, configuration, name):
    assert codec_name(codec, configuration) == name


def test_a_player_reads_status_and_track():
    track = {"Title": "Nachtfahrt", "Artist": "Die Blechbüchsen", "Album": "Funkstille"}
    track |= {"Duration": 243000, "TrackNumber": 1, "NumberOfTracks": 1, "Genre": ""}
    player = player_from_properties(
        PHONE_PLAYER,
        {"Device": PHONE, "Status": "playing", "Position": 1500, "Track": track},
        now=10.0,
    )
    assert player.device == PHONE and player.playing
    assert (player.title, player.artist, player.album) == (
        "Nachtfahrt",
        "Die Blechbüchsen",
        "Funkstille",
    )
    assert player.duration_ms == 243000
    assert player.position(10.0) == 1500


def test_the_position_is_counted_on_while_playing_and_held_while_paused():
    player = PhonePlayer(PHONE_PLAYER, PHONE, PLAYING, duration_ms=60_000, position_ms=1000)
    player = update_player(player, {"Position": 1000}, now=10.0)
    assert player.position(12.5) == 3500
    assert player.position(500.0) == 60_000  # never past the end
    # Paused without a position: held where it was counted to.
    paused = update_player(player, {"Status": PAUSED}, now=14.0)
    assert paused.position(14.0) == paused.position(99.0) == 5000
    # A seek: from the new place on.
    moved = update_player(paused, {"Status": PLAYING, "Position": 91_000}, now=20.0)
    assert moved.position(21.0) == 60_000  # capped at the end
    unbounded = update_player(PhonePlayer(PHONE_PLAYER, PHONE, PLAYING), {"Position": 91_000}, 20.0)
    assert unbounded.position(21.0) == 92_000


def test_a_track_without_duration_and_a_stream_without_volume():
    player = update_player(PhonePlayer(PHONE_PLAYER, PHONE), {"Track": {"Duration": 0}}, 0.0)
    assert player.duration_ms is None and player.title == ""
    stream = stream_from_properties("/x/fd1", {"Device": PHONE, "State": "pending", "Codec": 0})
    assert stream.volume is None and stream.codec == "SBC" and not stream.active
    louder = stream_from_properties("/x/fd2", {"Device": PHONE, "State": "active", "Volume": 300})
    assert louder.volume == 127 and louder.active


# --- The manager ----------------------------------------------------------------------


def test_a_phone_plays_to_the_radio_and_takes_none(manager, bus):
    phone = manager.device(PHONE)
    assert phone.plays_to_radio and not phone.audio
    assert not manager.device(SONY).plays_to_radio
    assert manager.phones == []  # paired, not connected
    manager.connect_device(phone)
    assert [d.path for d in manager.phones] == [PHONE]


def test_the_phones_player_and_stream_follow_bluez(manager, bus, clock):
    media = _Recorder(manager.media_changed)
    changed = _Recorder(manager.changed)
    assert manager.phone_player(PHONE) is None and manager.phone_stream(PHONE) is None

    bus.add_phone_player(status="paused")
    player = manager.phone_player(PHONE)
    assert player.path == PHONE_PLAYER and player.status == PAUSED
    assert player.title == TRACKS[0]["Title"]

    path = bus.add_phone_stream(volume=25)
    stream = manager.phone_stream(PHONE)
    assert stream.path == path and stream.codec == "aptX HD" and stream.volume == 25
    assert stream.state == "pending"
    # The radio's own stream to the headphones is no phone's.
    assert all(s.device != SONY for s in manager.phone_streams.values())
    assert manager.a2dp_device.path == SONY

    # Status, position and volume: only media_changed, the devices are untouched.
    changes = len(changed.calls)
    clock.now += 1
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Position", 4000)
    bus._set(path, MEDIA_TRANSPORT, "State", "active")
    bus._set(path, MEDIA_TRANSPORT, "Volume", 30)
    assert len(changed.calls) == changes
    assert manager.phone_player(PHONE).playing
    clock.now += 2
    assert manager.phone_player(PHONE).position(clock.now) == 6000
    assert manager.phone_stream(PHONE).active and manager.phone_stream(PHONE).volume == 30
    assert len(media.calls) >= 6

    # The phone stops sending: the stream goes, the player stays.
    bus.end_phone_stream()
    assert manager.phone_stream(PHONE) is None and manager.phone_player(PHONE) is not None


def test_commands_and_the_volume_go_to_the_phone(manager, bus):
    assert not manager.control_phone(PHONE, "Play")  # no player yet
    bus.add_phone_player()
    assert manager.control_phone(PHONE, "Play")
    assert bus.calls_of("Play") == [(PHONE_PLAYER, MEDIA_PLAYER, "Play", [])]
    assert manager.phone_player(PHONE).playing
    manager.control_phone(PHONE, "Next")
    assert manager.phone_player(PHONE).title == TRACKS[1]["Title"]
    with pytest.raises(ValueError):
        manager.control_phone(PHONE, "Eject")

    assert not manager.set_phone_volume(PHONE, 60)  # no stream yet
    path = bus.add_phone_stream(volume=25)
    assert manager.set_phone_volume(PHONE, 200)
    set_calls = [c for c in bus.calls if c[2] == "Set"]
    assert set_calls[-1][0] == path and set_calls[-1][3] == [MEDIA_TRANSPORT, "Volume", 127]
    assert manager.phone_stream(PHONE).volume == 127


def test_the_addressed_player_wins_and_everything_goes_with_the_device(manager, bus):
    bus.add_phone_player()
    other = f"{PHONE}/player1"
    bus.objects[other] = {MEDIA_PLAYER: {"Device": PHONE, "Status": "stopped"}}
    bus.interfaces_added.emit(other, {MEDIA_PLAYER: {"Device": PHONE, "Status": "stopped"}})
    assert manager.phone_player(PHONE).path == PHONE_PLAYER  # MediaControl1.Player
    bus.properties_changed.emit(PHONE, "org.bluez.MediaControl1", {"Player": other})
    assert manager.phone_player(PHONE).path == other

    bus.add_phone_stream()
    bus.interfaces_removed.emit(PHONE, [DEVICE])
    assert manager.phone_player(PHONE) is None and manager.phone_stream(PHONE) is None


def test_players_and_streams_are_read_at_the_start(bus, clock):
    bus.add_phone_player(status="playing")
    bus.add_phone_stream(state="active")
    manager = BluetoothManager(bus=bus)
    media = _Recorder(manager.media_changed)
    manager.start()
    assert manager.phone_player(PHONE).playing and manager.phone_stream(PHONE).active
    assert media.calls
