"""The radio page while a phone plays to the radio (`ui.touch.phone_view`): the chip to
the phone while the station plays, the phone in the place of the station while it plays,
the buttons beneath going to its player, the station shown again for an announcement.
On a BlueZ that answers from a table (`tests.fake_bluez`)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication

from net import wifi
from net.bluetooth import DEVICE, BluetoothManager
from net.bluetooth_media import MEDIA_PLAYER
from tests.fake_bluez import PHONE, PHONE_PLAYER, TRACKS, FakeBus
from tests.test_bluetooth_route import FakePactl, _FakeSystemVolume
from ui import receiver_controller
from ui.touch import backlight, settings_page
from ui.touch.phone_view import time_text
from ui.touch.window import TouchWindow


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def bus() -> FakeBus:
    return FakeBus()


@pytest.fixture
def window(monkeypatch, data_directory, make_controller, bus):
    """The touch window on a controller owning the sound system, its Bluetooth on the
    fake, the phone connected and paused."""
    monkeypatch.setattr(wifi, "find_nmcli", lambda: None)
    monkeypatch.setattr(backlight, "BACKLIGHT_CLASS", Path("nowhere") / "backlight")
    monkeypatch.setattr(receiver_controller, "SystemVolume", _FakeSystemVolume)
    monkeypatch.setattr(
        settings_page, "BluetoothManager", lambda parent=None: BluetoothManager(parent, bus=bus)
    )
    monkeypatch.setattr(
        receiver_controller,
        "BluetoothRoute",
        lambda bluetooth, parent=None: _route(bluetooth, bus, parent),
    )
    bus._set(PHONE, DEVICE, "Connected", True)
    bus.add_phone_player(status="paused")
    controller = make_controller(data_directory, start=False, system_volume=True)
    window = TouchWindow(controller)
    controller.start()
    window.show()
    yield window
    window.deleteLater()


def _route(bluetooth, bus, parent):
    from audio.bluetooth_route import BluetoothRoute

    return BluetoothRoute(bluetooth, parent, runner=FakePactl(bus))


def _commands(bus: FakeBus) -> list[str]:
    return [method for _path, interface, method, _args in bus.calls if interface == MEDIA_PLAYER]


def test_the_time_of_a_track():
    assert time_text(0) == "0:00"
    assert time_text(102_400) == "1:42"
    assert time_text(3_665_000) == "61:05"


def test_the_chip_offers_the_phone_while_the_station_plays(window, bus):
    radio = window._radio_page
    assert not radio.phone_shown()
    chip = radio._phone_chip
    assert chip.isVisible() and chip.text() == "Pixel 8"

    chip.click()  # the phone becomes the source and plays
    assert radio.phone_shown() and _commands(bus) == ["Play"]
    assert not chip.isVisible()


def test_the_phone_shows_what_plays_and_the_buttons_go_to_it(window, bus):
    radio = window._radio_page
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    bus.add_phone_stream(state="active")
    assert radio.phone_shown()
    panel = radio._phone_panel
    assert panel._name.text() == "Pixel 8"
    assert panel._codec.text() == "Bluetooth · aptX HD"
    assert panel._title.text() == TRACKS[0]["Title"]
    assert panel._artist.text() == TRACKS[0]["Artist"]
    assert panel.card.album.text() == TRACKS[0]["Album"]
    assert panel.card.left.text() == "−" + time_text(TRACKS[0]["Duration"])
    assert not panel.card.detail.isVisible()  # playing: no "Paused"

    radio._next_button.click()
    assert _commands(bus) == ["Next"] and panel._title.text() == TRACKS[1]["Title"]
    radio._previous_button.click()
    radio._play_button.click()
    assert _commands(bus) == ["Next", "Previous", "Pause"]
    assert panel.card.detail.text() == "Paused" and radio.phone_shown()

    # Back to the station: the chip of the panel, the phone paused.
    radio._play_button.click()
    panel.back.click()
    assert not radio.phone_shown() and _commands(bus)[-1] == "Pause"


def test_an_announcement_shows_the_station_and_then_the_phone_again(window, bus):
    radio = window._radio_page
    controller = window._controller
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    assert radio.phone_shown()
    controller.set_announcement_switching(True)
    controller._announcement_running = True
    controller._update_phone_interruptions()
    assert not radio.phone_shown() and not radio._phone_chip.isVisible()
    controller._announcement_running = False
    controller._update_phone_interruptions()
    assert radio.phone_shown()


def test_the_phone_going_gives_the_station_page_back(window, bus):
    radio = window._radio_page
    bus._set(PHONE_PLAYER, MEDIA_PLAYER, "Status", "playing")
    assert radio.phone_shown()
    bus._set(PHONE, DEVICE, "Connected", False)
    assert not radio.phone_shown() and not radio._phone_chip.isVisible()
