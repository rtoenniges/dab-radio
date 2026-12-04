"""A device asking to pair (`net.bluetooth.BluetoothManager.pairing_request`) over the
whole window: its name, the number both sides show where there is one to compare, and
"Refuse" and "Pair".

It comes up wherever the radio is: a phone pairs from its side while the radio is
visible (Settings › Bluetooth › "Visible to phones"), and a phone the radio pairs asks
the same. Like a notification, a tap beside it does nothing, and its buttons take a tap
only `GUARD_MS` after it appeared, since it comes unasked. It goes with the question:
answered, or ended by the other side or by BlueZ, which waits for the answer only so
long. The name comes from the device and is shown as plain text.
"""

from __future__ import annotations

from PyQt6.QtCore import QElapsedTimer, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from i18n import tr
from net.bluetooth import BluetoothManager, PairingRequest
from ui.touch.notification_view import GUARD_MS, PANEL_MARGIN
from ui.touch.overlay import SHEET_WIDTH, Overlay
from ui.touch.widgets import set_role


def passkey_text(passkey: int) -> str:
    """The six digits of a passkey in two groups, as phones show them: "482 913"."""
    digits = f"{passkey:06d}"
    return f"{digits[:3]} {digits[3:]}"


class PairingDialog(Overlay):
    """Shows the device asking to pair while one does; see the module docstring."""

    def __init__(
        self, parent: QWidget, bluetooth: BluetoothManager, guard_ms: int = GUARD_MS
    ) -> None:
        super().__init__(parent)
        self._bluetooth = bluetooth
        self._guard_ms = guard_ms
        self._request: PairingRequest | None = None
        self._since = QElapsedTimer()
        self.panel.setFixedWidth(SHEET_WIDTH)

        self.title = set_role(QLabel(), "headline")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setWordWrap(True)
        self.text = set_role(QLabel(), "muted")
        self.text.setWordWrap(True)
        self.passkey = set_role(QLabel(), "passkey")
        self.passkey.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Translators: says no to a device asking to pair with the radio.
        self.refuse_button = QPushButton(tr("Refuse"))
        self.refuse_button.clicked.connect(lambda: self._answer(False))
        self.pair_button = set_role(QPushButton(tr("Pair")), "accent")
        self.pair_button.clicked.connect(lambda: self._answer(True))
        buttons = QHBoxLayout()
        buttons.setSpacing(12)
        buttons.addWidget(self.refuse_button)
        buttons.addStretch()
        buttons.addWidget(self.pair_button)

        layout = QVBoxLayout(self.panel)
        layout.setContentsMargins(PANEL_MARGIN, 20, PANEL_MARGIN, 20)
        layout.setSpacing(16)
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        layout.addWidget(self.passkey)
        layout.addLayout(buttons)

        bluetooth.pairing_changed.connect(self._follow)
        self._follow()

    @property
    def request(self) -> PairingRequest | None:
        """The question on display."""
        return self._request

    def _follow(self) -> None:
        request = self._bluetooth.pairing_request
        if request is None:
            self._request = None
            self.hide()
            return
        if request != self._request:
            self._since.start()  # a new question: the finger gets its pause again
        self._request = request
        self.title.setText(tr("Pair with “{name}”?").format(name=request.name))
        if request.passkey is not None:
            self.text.setText(
                tr("Does the phone show the same number? Then tap “Pair” there and here.")
            )
            self.passkey.setText(passkey_text(request.passkey))
        else:
            self.text.setText(
                tr("It shows no number to compare. Pair only with a device you know.")
            )
        self.passkey.setVisible(request.passkey is not None)
        self.show_over()

    def _place_panel(self) -> None:
        """As high as its texts need at its fixed width (see
        `NotificationDialog._place_panel`)."""
        width = self.panel.width()
        layout = self.panel.layout()
        height = layout.totalHeightForWidth(width)
        if height < 0:
            height = layout.totalSizeHint().height()
        self.panel.resize(width, height)
        self.panel.move((self.width() - width) // 2, (self.height() - self.panel.height()) // 2)

    def _answer(self, yes: bool) -> None:
        if self._request is None or self._since.elapsed() < self._guard_ms:
            return
        if yes:
            self._bluetooth.accept_pairing()
        else:
            self._bluetooth.refuse_pairing()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """A tap beside the panel: it stays."""
        event.accept()
