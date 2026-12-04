"""Which source the radio plays: the station (DAB), or a phone that plays to it over
Bluetooth (`net.bluetooth_media`); without a widget, held by the receiver controller.

The rules:
- A phone that starts to play becomes the source, as with any Bluetooth loudspeaker. What
  counts is its player saying so (AVRCP status "playing"), not the stream alone: a phone
  sends the sounds of its notifications over the same stream, and these are not to take
  the radio from its station.
- Choosing a station (`leave`) goes back to it and pauses the phone; `select` goes to the
  phone and lets it play. Paused on the phone, the phone stays the source.
- A phone going (disconnected) gives the station back.
- An announcement or an emergency warning, and a recording played, interrupt the phone
  (`set_interruptions`): it is paused and the station is heard; after an announcement or
  a warning the phone plays on where it played before, after a recording it waits.

Reception goes on all the while, so that announcements and warnings are noticed at all.
A phone plays into a sink of its own all the while it plays (`audio.outputs.PHONE_SINK`,
set up on the Pi); the radio reads that sink's monitor whenever the phone is the source
and nothing interrupts it (`audio.player.AudioPlayer.play_input`), else the phone goes
unheard.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from PyQt6.QtCore import QObject, pyqtSignal

from audio.outputs import PHONE_INPUT
from net.bluetooth import BluetoothManager, Device
from net.bluetooth_media import PhonePlayer, PhoneStream

logger = logging.getLogger(__name__)
_clock = time.monotonic

# Why a phone is interrupted (`set_interruptions`).
ALERT = "alert"
ANNOUNCEMENT = "announcement"
RECORDING = "recording"
# After these the phone plays on where it played before; after a recording it waits.
_RESUMING = frozenset({ALERT, ANNOUNCEMENT})


@dataclass(frozen=True)
class PhoneState:
    """What a surface shows of the phone: the one that is the source, else the one that
    connected last."""

    path: str
    name: str
    active: bool  # the source of the radio
    interrupted: bool  # the source, but the station is heard for the moment
    player: PhonePlayer | None
    stream: PhoneStream | None

    @property
    def playing(self) -> bool:
        return self.player is not None and self.player.playing

    @property
    def codec(self) -> str:
        return "" if self.stream is None else self.stream.codec

    def position_ms(self, now: float | None = None) -> int:
        if self.player is None:
            return 0
        return self.player.position(_clock() if now is None else now)


class PhoneSource(QObject):
    """The source of the radio and the rules between station and phone (see above)."""

    changed = pyqtSignal()  # the phone, its player or stream, the source
    # The input to play in place of the station (`audio.outputs.PHONE_INPUT`), None for
    # the station.
    input_wanted = pyqtSignal(object)
    # A phone started to play by itself and is the source now (a recording playing is
    # to end: the latest wish counts).
    took_over = pyqtSignal()

    def __init__(self, bluetooth: BluetoothManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bluetooth = bluetooth
        self._device: str | None = None  # the phone that is the source, or was last
        self._active = False
        self._interruptions: frozenset[str] = frozenset()
        self._resume_play = False
        # Whether each player played at the last look, for the start of playing.
        self._was_playing: dict[str, bool] = {}
        # What was asked of the player last.
        self._input: str | None = None
        bluetooth.media_changed.connect(self._on_media_changed)
        bluetooth.changed.connect(self._on_devices_changed)

    def start(self) -> None:
        """Takes in what BlueZ knows already, once its signals are followed: a phone
        playing at the start is the source."""
        self._on_media_changed()

    # --- State ----------------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self._active

    @property
    def interrupted(self) -> bool:
        return bool(self._interruptions)

    @property
    def state(self) -> PhoneState | None:
        """The phone to show: the source, else the one connected last; None without a
        phone connected."""
        device = self._shown_device()
        if device is None:
            return None
        return PhoneState(
            path=device.path,
            name=device.name,
            active=self._active,
            interrupted=self._active and bool(self._interruptions),
            player=self._bluetooth.phone_player(device.path),
            stream=self._bluetooth.phone_stream(device.path),
        )

    def _shown_device(self) -> Device | None:
        if self._device is not None:
            device = self._bluetooth.device(self._device)
            if device is not None and device.connected:
                return device
        return next(iter(self._bluetooth.phones), None)

    # --- What the listener does -----------------------------------------------------------

    def select(self) -> None:
        """The phone becomes the source and plays (the chip on the radio page)."""
        device = self._shown_device()
        if device is None:
            return
        self._device = device.path
        self._set_active(True)
        if not self._interruptions:
            self._command("Play")

    def leave(self) -> None:
        """Back to the station (a station chosen); the phone is paused."""
        if not self._active:
            return
        self._pause()
        self._set_active(False)

    def toggle(self) -> None:
        """Play or pause on the phone."""
        state = self.state
        if state is None:
            return
        if not self._active:
            self.select()
        elif state.playing:
            self._command("Pause")
        else:
            self._command("Play")

    def next_track(self) -> None:
        if self._active:
            self._command("Next")

    def previous_track(self) -> None:
        if self._active:
            self._command("Previous")

    def set_interruptions(self, reasons: frozenset[str]) -> None:
        """What interrupts the phone now (ALERT, ANNOUNCEMENT, RECORDING); empty for
        nothing."""
        reasons = frozenset(reasons)
        if reasons == self._interruptions:
            return
        before = self._interruptions
        self._interruptions = reasons
        if self._active:
            if reasons and not before:
                player = self._player()
                self._resume_play = (
                    player is not None and player.playing and bool(reasons & _RESUMING)
                )
                self._pause()
                logger.info("The phone is interrupted (%s)", ", ".join(sorted(reasons)))
            elif before and not reasons:
                logger.info("The phone is the source again")
                if self._resume_play:
                    self._command("Play")
                self._resume_play = False
        self._update_input()
        self.changed.emit()

    # --- Following BlueZ ------------------------------------------------------------------

    def _on_media_changed(self) -> None:
        started = None
        playing_now: dict[str, bool] = {}
        for path, player in self._bluetooth.players.items():
            playing_now[path] = player.playing
            if player.playing and not self._was_playing.get(path, False):
                started = player
        self._was_playing = playing_now
        if started is not None and not (self._active and self._device == started.device):
            device = self._bluetooth.device(started.device)
            if device is not None and device.plays_to_radio:
                logger.info("%s started to play; it is the source now", device.name)
                self._device = device.path
                self._set_active(True)
                self.took_over.emit()
        self._update_input()
        self.changed.emit()

    def _on_devices_changed(self) -> None:
        if self._active and self._device is not None:
            device = self._bluetooth.device(self._device)
            if device is None or not device.connected:
                logger.info("The phone went; back to the station")
                self._set_active(False)
        self._update_input()
        self.changed.emit()

    # --- Helpers --------------------------------------------------------------------------

    def _set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            if not active:
                self._resume_play = False
            self._update_input()
            self.changed.emit()

    def _player(self) -> PhonePlayer | None:
        return None if self._device is None else self._bluetooth.phone_player(self._device)

    def _pause(self) -> None:
        player = self._player()
        if player is not None and player.playing:
            self._command("Pause")

    def _command(self, command: str) -> None:
        if self._device is not None:
            self._bluetooth.control_phone(self._device, command)

    def _update_input(self) -> None:
        """Asks the player for the phone's input while the phone is the source and
        nothing interrupts it, else for the station."""
        heard = self._active and not self._interruptions and self._device is not None
        wanted = PHONE_INPUT if heard else None
        if wanted != self._input:
            self._input = wanted
            self.input_wanted.emit(wanted)
