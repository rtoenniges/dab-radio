"""Pairing from the phone on the touch surface: the button "Visible to phones" on the
Bluetooth page (`ui.touch.bluetooth_view`) and the question with the number over the
whole window (`ui.touch.pairing_view`), on a BlueZ that answers from a table
(`tests.fake_bluez`)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from net import bluetooth as bluetooth_module
from net import wifi
from net.bluetooth import ADAPTER, ERROR_REJECTED, BluetoothManager
from tests.fake_bluez import HCI0, IPHONE, FakeBus
from ui.touch import backlight, settings_page
from ui.touch.bluetooth_view import BluetoothView
from ui.touch.notification_view import GUARD_MS
from ui.touch.pairing_view import PairingDialog, passkey_text
from ui.touch.window import SCREEN_HEIGHT, SCREEN_WIDTH, TouchWindow


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window():
    window = QWidget()
    window.resize(SCREEN_WIDTH, SCREEN_HEIGHT)
    window.show()
    yield window
    window.deleteLater()


@pytest.fixture
def bus() -> FakeBus:
    return FakeBus()


@pytest.fixture
def manager(bus):
    manager = BluetoothManager(bus=bus)
    manager.start()
    yield manager
    manager.shutdown()


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 1000.0

        def __call__(self) -> float:
            return self.now

    clock = Clock()
    monkeypatch.setattr(bluetooth_module, "_clock", clock)
    return clock


def _phone_asks(manager: BluetoothManager, bus: FakeBus, passkey: int | None = 482913) -> None:
    """A phone the radio does not know pairs while the radio is visible."""
    manager.set_visible(True)
    bus.add_device()
    if passkey is None:
        manager.answer_agent("RequestAuthorization", [IPHONE], "the call")
    else:
        manager.answer_agent("RequestConfirmation", [IPHONE, passkey], "the call")


def _tap(button) -> None:
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def test_the_passkey_shows_in_two_groups_of_three():
    assert passkey_text(482913) == "482 913"
    assert passkey_text(7) == "000 007"


def test_the_question_shows_the_name_and_the_number_and_pair_says_yes(window, manager, bus):
    dialog = PairingDialog(window, manager, guard_ms=0)
    assert not dialog.isVisible()

    _phone_asks(manager, bus)
    assert dialog.isVisible() and dialog.geometry() == window.rect()
    assert dialog.title.text() == "Pair with “iPhone”?"
    assert dialog.text.text().startswith("Does the phone show the same number?")
    assert dialog.passkey.text() == "482 913" and dialog.passkey.isVisible()

    _tap(dialog.pair_button)
    assert bus.answered[-1] == ("the call", [])
    assert not dialog.isVisible() and dialog.request is None


def test_refuse_says_no(window, manager, bus):
    dialog = PairingDialog(window, manager, guard_ms=0)
    _phone_asks(manager, bus)
    _tap(dialog.refuse_button)
    assert bus.refused[-1][:2] == ("the call", ERROR_REJECTED)
    assert not dialog.isVisible()


def test_without_a_number_it_says_so(window, manager, bus):
    dialog = PairingDialog(window, manager, guard_ms=0)
    _phone_asks(manager, bus, passkey=None)
    assert dialog.isVisible() and not dialog.passkey.isVisible()
    assert dialog.text.text().startswith("It shows no number to compare")


def test_it_goes_when_bluez_stops_asking_and_stays_on_a_tap_beside(window, manager, bus):
    dialog = PairingDialog(window, manager, guard_ms=0)
    _phone_asks(manager, bus)
    QTest.mouseClick(dialog, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert dialog.isVisible() and manager.pairing_request is not None

    manager.answer_agent("Cancel", [])
    assert not dialog.isVisible()


def test_its_buttons_wait_a_moment_after_it_came_up(window, manager, bus):
    dialog = PairingDialog(window, manager)
    _phone_asks(manager, bus)
    _tap(dialog.pair_button)
    assert manager.pairing_request is not None  # a finger on its way elsewhere
    QTest.qWait(GUARD_MS + 50)
    _tap(dialog.pair_button)
    assert manager.pairing_request is None and bus.answered[-1] == ("the call", [])


def test_the_button_makes_the_radio_visible_and_counts_down(window, manager, bus, clock):
    view = BluetoothView(manager, window)
    view.resize(SCREEN_WIDTH - 200, 520)
    view.show()
    button = view.visible_button
    assert button.isEnabled() and (button.property("role") or "") == ""
    assert view.message.text().startswith("Put the audio device in pairing mode")

    _tap(button)
    assert manager.visible and button.property("role") == "accent"
    assert view.message.text() == "Visible as “DAB+ Radio” · 3:00 left · pair on the phone"
    clock.now += 21
    view._countdown.timeout.emit()
    assert view.message.text() == "Visible as “DAB+ Radio” · 2:39 left · pair on the phone"

    _tap(button)  # again: no longer visible
    assert not manager.visible and (button.property("role") or "") == ""
    assert view.message.text().startswith("Put the audio device in pairing mode")
    assert not view._countdown.isActive()

    bus._set(HCI0, ADAPTER, "Powered", False)
    assert not button.isEnabled()


def test_visible_for_good_shows_no_time(window, manager, bus):
    view = BluetoothView(manager, window)
    view.show()
    bus._set(HCI0, ADAPTER, "DiscoverableTimeout", 0)
    bus._set(HCI0, ADAPTER, "Discoverable", True)
    assert view.message.text() == "Visible as “raspberrypi” · pair on the phone"


def test_the_window_asks_over_every_page_and_wakes_the_screen(
    data_directory, make_controller, monkeypatch, bus
):
    monkeypatch.setattr(wifi, "find_nmcli", lambda: None)
    monkeypatch.setattr(backlight, "BACKLIGHT_CLASS", Path("nowhere") / "backlight")
    monkeypatch.setattr(
        settings_page, "BluetoothManager", lambda parent=None: BluetoothManager(parent, bus=bus)
    )
    controller = make_controller(data_directory, start=False)
    window = TouchWindow(controller)
    controller.start()
    window.show()
    woken = []
    monkeypatch.setattr(window._screen, "touched", lambda: woken.append(True))

    _phone_asks(window._settings_page.bluetooth, bus)

    dialog = window._pairing_dialog
    assert dialog.isVisible() and dialog.geometry() == window.rect()
    assert dialog.passkey.text() == "482 913"
    assert woken == [True]
    window.close()
