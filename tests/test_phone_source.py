"""Station or phone (`ui.phone_source`): a phone that starts to play takes over, a station
chosen takes back, announcements, warnings and recordings interrupt; and the controller
around it (`ReceiverController.phone_state` and the rest), on a BlueZ that answers from a
table (`tests.fake_bluez`)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from audio import outputs
from audio import player as audio_player
from audio.bluetooth_route import BluetoothRoute
from audio.outputs import PHONE_INPUT
from audio.system_volume import raw_of_share
from dab.announcement import AnnouncementStatus
from dab.fig import Announcement
from net.bluetooth import DEVICE, MEDIA_TRANSPORT, BluetoothManager
from net.bluetooth_media import MEDIA_PLAYER
from tests.fake_bluez import PHONE, PHONE_PLAYER, FakeBus
from tests.fake_receiver import ENSEMBLE_5C, SERVICES_5C
from tests.test_audio_outputs import HEADPHONES, SPEAKER, _FakeMediaDevices
from tests.test_audio_outputs import _FakeSystemVolume as _RecordingSystemVolume
from tests.test_bluetooth_route import FakePactl, _FakeSystemVolume
from ui import receiver_controller
from ui.phone_source import ALERT, ANNOUNCEMENT, RECORDING, PhoneSource

PREFIX = PHONE_INPUT  # the monitor of the sink the phone plays into


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


class _Recorder:
    def __init__(self, signal) -> None:
        self.calls: list[tuple] = []
        signal.connect(lambda *args: self.calls.append(args))

    @property
    def last(self) -> object:
        return self.calls[-1][0] if self.calls else "nothing"


@pytest.fixture
def bus() -> FakeBus:
    return FakeBus()


@pytest.fixture
def bluetooth(bus) -> BluetoothManager:
    manager = BluetoothManager(bus=bus)
    manager.start()
    return manager


def _connect_phone(bus: FakeBus, status: str = "paused") -> None:
    bus._set(PHONE, DEVICE, "Connected", True)
    bus.add_phone_player(status=status)


def _play_on_the_phone(bus: FakeBus) -> None:
    """The listener presses play on the phone: its player says so, then it sends."""
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="pending")


def _commands(bus: FakeBus) -> list[str]:
    return [method for _path, interface, method, _args in bus.calls if interface == MEDIA_PLAYER]


@pytest.fixture
def phone(bluetooth, bus):
    _connect_phone(bus)
    source = PhoneSource(bluetooth)
    source.start()
    return source


def test_a_phone_that_starts_to_play_becomes_the_source(phone, bus):
    inputs = _Recorder(phone.input_wanted)
    took_over = _Recorder(phone.took_over)
    state = phone.state
    assert state.name == "Pixel 8" and not state.active and not state.playing

    _play_on_the_phone(bus)
    assert phone.active and took_over.calls and inputs.last == PREFIX
    state = phone.state
    assert state.playing and state.codec == "aptX HD" and not state.interrupted

    # Paused on the phone: still the source.
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "paused")
    assert phone.active and inputs.last == PREFIX


def test_a_notification_sound_takes_nothing_over(phone, bus):
    """The phone sends without its player playing (the sound of a notification)."""
    inputs = _Recorder(phone.input_wanted)
    bus.add_phone_stream(state="pending")
    assert not phone.active and inputs.calls == []


def test_a_phone_playing_at_the_start_is_the_source(bluetooth, bus):
    _connect_phone(bus, status="playing")
    source = PhoneSource(bluetooth)
    inputs = _Recorder(source.input_wanted)
    assert not source.active  # not before its start
    source.start()
    assert source.active and inputs.last == PREFIX


def test_choosing_the_phone_plays_it_and_a_station_pauses_it(phone, bus):
    inputs = _Recorder(phone.input_wanted)
    phone.select()
    assert phone.active and _commands(bus) == ["Play"] and inputs.last == PREFIX

    phone.next_track()
    phone.previous_track()
    assert _commands(bus) == ["Play", "Next", "Previous"]

    phone.leave()
    assert not phone.active and _commands(bus)[-1] == "Pause" and inputs.last is None
    phone.next_track()  # the station plays: nothing goes to the phone
    assert _commands(bus)[-1] == "Pause"
    phone.leave()  # nothing more to leave
    assert _commands(bus).count("Pause") == 1


def test_toggle_plays_and_pauses_and_chooses_the_phone_first(phone, bus):
    phone.toggle()
    assert phone.active and _commands(bus) == ["Play"]
    phone.toggle()
    assert _commands(bus) == ["Play", "Pause"]
    phone.toggle()
    assert _commands(bus) == ["Play", "Pause", "Play"]


def test_a_new_stream_asks_for_nothing_new(phone, bus):
    """The phone plays into its sink all the while: the input stays the same over the
    streams it starts."""
    inputs = _Recorder(phone.input_wanted)
    _play_on_the_phone(bus)
    assert inputs.calls == [(PREFIX,)]
    bus.end_phone_stream()
    bus.add_phone_stream(state="pending")  # the phone started anew
    assert inputs.calls == [(PREFIX,)]


def test_the_phone_going_gives_the_station_back(phone, bus):
    inputs = _Recorder(phone.input_wanted)
    _play_on_the_phone(bus)
    bus._set(PHONE, DEVICE, "Connected", False)
    assert not phone.active and inputs.last is None
    assert phone.state is None


def test_an_announcement_pauses_the_phone_and_it_plays_on_after(phone, bus):
    inputs = _Recorder(phone.input_wanted)
    _play_on_the_phone(bus)
    phone.set_interruptions(frozenset({ANNOUNCEMENT}))
    assert _commands(bus) == ["Pause"] and inputs.last is None
    assert phone.state.interrupted and phone.active
    phone.set_interruptions(frozenset({ANNOUNCEMENT, ALERT}))  # a warning on top
    assert _commands(bus) == ["Pause"]
    phone.set_interruptions(frozenset())
    assert _commands(bus) == ["Pause", "Play"] and inputs.last == PREFIX


def test_after_a_recording_the_phone_waits(phone, bus):
    _play_on_the_phone(bus)
    phone.set_interruptions(frozenset({RECORDING}))
    assert _commands(bus) == ["Pause"]
    phone.set_interruptions(frozenset())
    assert _commands(bus) == ["Pause"] and phone.active


def test_a_paused_phone_stays_paused_after_an_announcement(phone, bus):
    phone.select()
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "paused")
    phone.set_interruptions(frozenset({ANNOUNCEMENT}))
    phone.set_interruptions(frozenset())
    assert _commands(bus) == ["Play"]  # only the one of `select`


# --- The controller -------------------------------------------------------------------


@pytest.fixture
def radio(monkeypatch, data_directory, make_controller, bluetooth, bus):
    """A controller owning the sound system with the fake's Bluetooth attached, the
    phone connected and paused."""
    monkeypatch.setattr(receiver_controller, "SystemVolume", _FakeSystemVolume)
    controller = make_controller(data_directory, system_volume=True)
    route = BluetoothRoute(bluetooth, runner=FakePactl(bus))
    _connect_phone(bus)
    controller.attach_bluetooth(bluetooth, route)
    return controller


def _receive_5c(controller, fake_workers) -> None:
    controller.start_reception()
    worker = fake_workers[-1]
    controller.dsp_worker.stream_restarted.emit(worker.tuning)
    controller.dsp_worker.services_updated.emit(ENSEMBLE_5C, list(SERVICES_5C), {})


def test_the_controller_plays_the_phone_and_a_station_takes_it_back(radio, bus, fake_workers):
    inputs = _Recorder(radio._audio_input_set)
    changes = _Recorder(radio.phone_changed)
    assert radio.phone_state.name == "Pixel 8" and not radio.phone_state.active

    _play_on_the_phone(bus)
    assert radio.phone_state.active and inputs.last == PREFIX and changes.calls

    radio.select_service(SERVICES_5C[1][0])
    assert not radio.phone_state.active and inputs.last is None
    assert _commands(bus)[-1] == "Pause"

    radio.select_phone()
    assert radio.phone_state.active and _commands(bus)[-1] == "Play"
    radio.play_service("5C", SERVICES_5C[0][0])
    assert not radio.phone_state.active


def test_an_announcement_interrupts_the_phone_only_while_switching_is_on(radio, bus, fake_workers):
    _receive_5c(radio, fake_workers)
    _play_on_the_phone(bus)
    traffic = Announcement(cluster_id=1, flags=0x0002, new=True, subchannel_id=9)
    running = AnnouncementStatus(None, alarm_enabled=False, active=traffic)
    quiet = AnnouncementStatus(None, alarm_enabled=False)

    radio.set_announcement_switching(False)
    radio.dsp_worker.announcement_ready.emit(running)
    assert not radio.phone_state.interrupted

    radio.set_announcement_switching(True)
    assert radio.phone_state.interrupted and _commands(bus)[-1] == "Pause"
    radio.dsp_worker.announcement_ready.emit(quiet)
    assert not radio.phone_state.interrupted and _commands(bus)[-1] == "Play"


def test_choosing_the_phone_ends_a_recording(radio, bus):
    radio._playback_source_id = "rec"  # a recording playing
    radio._update_phone_interruptions()
    radio.select_phone()
    assert radio.playback_source_id is None and not radio.phone_state.interrupted


def test_without_the_sound_system_no_phone_is_taken(
    monkeypatch, data_directory, make_controller, bluetooth, bus
):
    monkeypatch.setattr(receiver_controller, "SystemVolume", _FakeSystemVolume)
    controller = make_controller(data_directory)
    controller.attach_bluetooth(bluetooth)
    _connect_phone(bus)
    _play_on_the_phone(bus)
    assert controller.phone_state is None
    controller.select_phone()  # nothing to do
    assert _commands(bus) == []


def test_the_phones_stream_is_not_the_radios(radio, bluetooth, bus):
    """The phone's stream to the radio does not count as the radio's A2DP stream."""
    _play_on_the_phone(bus)
    path = next(p for p, i in bus.objects.items() if MEDIA_TRANSPORT in i and PHONE in p)
    assert bluetooth.device(PHONE).a2dp is False and path in bluetooth.phone_streams


# --- A volume of its own -------------------------------------------------------------


def _stream_path(bus: FakeBus) -> str:
    return next(
        p
        for p, i in bus.objects.items()
        if MEDIA_TRANSPORT in i and i[MEDIA_TRANSPORT]["Device"] == PHONE
    )


def _volume_sets(bus: FakeBus) -> list[int]:
    return [
        args[2] for _p, _i, method, args in bus.calls if method == "Set" and args[1] == "Volume"
    ]


def test_the_slider_is_the_phones_volume_while_it_plays(radio, bus, monkeypatch):
    monkeypatch.setattr(receiver_controller, "PHONE_VOLUME_SETTLE_S", 0.0)
    gains = _Recorder(radio._volume_changed)
    slider = _Recorder(radio.volume_changed)
    radio.set_volume_percent(30)  # the station's
    assert radio.volume_percent == 30

    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active", volume=64)
    assert radio.volume_percent == 50 and radio.volume_device_percent == 50
    # PipeWire applies the phone's volume: the player adds only the maximum, 0 dB.
    assert gains.last == pytest.approx(1.0)
    radio.set_volume_ceiling_db(-6)
    assert gains.last == pytest.approx(10 ** (-6 / 20))

    # The slider sets the phone; the station's volume stays.
    radio.set_volume_percent(25)
    assert _volume_sets(bus) == [32] and radio.volume_percent == 25
    assert radio._volume_percent == 30

    # The phone's keys move the slider.
    changes = len(slider.calls)
    bus._set(_stream_path(bus), MEDIA_TRANSPORT, "Volume", 76)
    assert radio.volume_percent == 60 and len(slider.calls) > changes

    # Back to the station: its volume, and the player at it again.
    radio.leave_phone()
    assert radio.volume_percent == 30
    assert gains.last == pytest.approx(10 ** (receiver_controller.volume_db(30, -6) / 20))


def test_the_phones_answer_right_after_a_set_does_not_move_the_slider(radio, bus, monkeypatch):
    monkeypatch.setattr(receiver_controller, "PHONE_VOLUME_SETTLE_S", 60.0)
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active", volume=64)
    radio.set_volume_percent(37)  # 47 of 127
    bus._set(_stream_path(bus), MEDIA_TRANSPORT, "Volume", 45)  # its nearest step
    assert radio.volume_percent == 37


def test_a_volume_set_without_a_stream_goes_to_the_next(radio, bus, monkeypatch):
    monkeypatch.setattr(receiver_controller, "PHONE_VOLUME_SETTLE_S", 0.0)
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")  # no stream yet
    radio.set_volume_percent(20)
    assert _volume_sets(bus) == [] and radio.volume_percent == 20
    bus.add_phone_stream(state="pending", volume=64)
    assert _volume_sets(bus) == [25] and radio.volume_percent == 20


def test_an_announcement_shows_the_stations_volume(radio, bus, fake_workers):
    radio.set_volume_percent(30)
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active", volume=127)
    assert radio.volume_percent == 100
    radio.set_announcement_switching(True)
    radio._announcement_running = True
    radio._update_phone_interruptions()
    assert radio.volume_percent == 30


def test_one_volume_set_at_a_time_and_the_newest_after_it(radio, bus, monkeypatch):
    """Dragged, the slider sets many values; BlueZ refuses most of a fast row (the phone
    has not asked anew to be told), so they go one at a time, the newest last."""
    monkeypatch.setattr(receiver_controller, "PHONE_VOLUME_SETTLE_S", 0.0)
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active", volume=64)
    bus.holding = True
    for percent in (20, 25, 30):
        radio.set_volume_percent(percent)
    assert _volume_sets(bus) == [25]  # 20 % of 127, on its way
    bus.release()
    assert _volume_sets(bus) == [25, 38] and radio.volume_percent == 30
    assert _stream_volume(bus) == 38


def test_a_new_stream_with_the_old_volume_gets_the_radios(radio, bus, monkeypatch):
    """The phone starts anew (paused and played): BlueZ's new stream may bring the volume
    from before the radio's set; the slider stays, and the stream gets the radio's."""
    monkeypatch.setattr(receiver_controller, "PHONE_VOLUME_SETTLE_S", 0.0)
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active", volume=10)
    radio.set_volume_percent(50)
    assert _volume_sets(bus) == [64]
    bus.end_phone_stream()
    bus.add_phone_stream(state="pending", volume=10)
    assert radio.volume_percent == 50 and _volume_sets(bus) == [64, 64]

    # The phone's keys after that: the slider follows them again.
    bus._set(_stream_path(bus), MEDIA_TRANSPORT, "Volume", 20)
    assert radio.volume_percent == 16
    bus.end_phone_stream()
    bus.add_phone_stream(state="pending", volume=30)  # changed on the phone meanwhile
    assert radio.volume_percent == 24 and _volume_sets(bus) == [64, 64]


def _stream_volume(bus: FakeBus) -> int:
    return bus.objects[_stream_path(bus)][MEDIA_TRANSPORT]["Volume"]


# --- Headphones applying the level themselves -------------------------------------------


@pytest.fixture
def headphones_radio(monkeypatch, data_directory, make_controller, bluetooth, bus):
    """A controller playing to Bluetooth headphones that apply the level themselves
    (the system sets their volume), the phone connected and paused; the sets of the
    headphones' volume are recorded."""
    monkeypatch.setattr(outputs, "QMediaDevices", _FakeMediaDevices)
    monkeypatch.setattr(audio_player, "QMediaDevices", _FakeMediaDevices)
    monkeypatch.setattr(receiver_controller, "QMediaDevices", _FakeMediaDevices)
    _FakeMediaDevices.instances.clear()
    _FakeMediaDevices.change([SPEAKER, HEADPHONES], HEADPHONES)
    _RecordingSystemVolume.instances.clear()
    monkeypatch.setattr(receiver_controller, "SystemVolume", _RecordingSystemVolume)
    monkeypatch.setattr(receiver_controller, "PHONE_LEVEL_DELAY_MS", 30)
    controller = make_controller(data_directory, system_volume=True)
    route = BluetoothRoute(bluetooth, runner=FakePactl(bus))
    _connect_phone(bus)
    controller.attach_bluetooth(bluetooth, route)
    controller._audio_player.output_changed.emit(HEADPHONES.id(), "WH-1000XM4")
    controller.set_volume_percent(30)
    return controller


def test_headphones_go_up_to_the_phones_level_only_after_the_station_played_out(
    headphones_radio, bus
):
    """Up at once, the station's audio still on its way would play at the top of the
    headphones' range for a moment."""
    radio = headphones_radio
    (system,) = _RecordingSystemVolume.instances
    headphones = HEADPHONES.id().decode()
    held = _Recorder(radio._audio_held)
    inputs = _Recorder(radio._audio_input_set)
    station = (headphones, raw_of_share(0.30))
    phone = (headphones, raw_of_share(1.0))
    assert system.sets[-1] == station

    radio.select_phone()
    assert inputs.last == PREFIX
    assert system.sets[-1] == station and held.last is True  # the station plays out
    radio.set_volume_ceiling_db(0)  # anything applying the level meanwhile: the same
    assert system.sets[-1] == station

    QTest.qWait(80)
    assert system.sets[-1] == phone and held.last is False

    # Back to the station: down at once, nothing to wait for.
    radio.leave_phone()
    assert system.sets[-1] == station and held.last is False


def test_back_to_the_station_before_the_wait_is_over_keeps_its_level(headphones_radio, bus):
    radio = headphones_radio
    (system,) = _RecordingSystemVolume.instances
    held = _Recorder(radio._audio_held)
    radio.select_phone()
    radio.leave_phone()
    assert held.last is False
    QTest.qWait(80)
    assert system.sets[-1] == (HEADPHONES.id().decode(), raw_of_share(0.30))


def test_an_announcement_ending_raises_the_level_after_the_wait_as_well(
    headphones_radio, bus, fake_workers
):
    radio = headphones_radio
    (system,) = _RecordingSystemVolume.instances
    headphones = HEADPHONES.id().decode()
    _receive_5c(radio, fake_workers)
    radio.set_announcement_switching(True)
    _play_on_the_phone(bus)
    QTest.qWait(80)
    assert system.sets[-1] == (headphones, raw_of_share(1.0))
    traffic = Announcement(cluster_id=1, flags=0x0002, new=True, subchannel_id=9)
    radio.dsp_worker.announcement_ready.emit(
        AnnouncementStatus(None, alarm_enabled=False, active=traffic)
    )
    assert system.sets[-1] == (headphones, raw_of_share(0.30))  # down at once

    radio.dsp_worker.announcement_ready.emit(AnnouncementStatus(None, alarm_enabled=False))
    assert system.sets[-1] == (headphones, raw_of_share(0.30))  # the announcement plays out
    QTest.qWait(80)
    assert system.sets[-1] == (headphones, raw_of_share(1.0))


def test_a_loudspeaker_takes_the_phones_level_at_once(radio, bus):
    """The player attenuates for it, and the new gain reaches it after the input: the
    station's audio is gone by then."""
    held = _Recorder(radio._audio_held)
    radio.select_phone()
    assert held.calls == [] and radio._phone_level
