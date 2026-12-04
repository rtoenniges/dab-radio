"""The radio page while a phone plays to the radio over Bluetooth (`ui.phone_source`): in
the place of slideshow and station, the phone with what its player says (title, artist,
album, how far the track has played), and a chip back to the station. The buttons
beneath (previous, play/pause, next) stay the radio page's; it routes them to the phone.

AVRCP brings no picture from most phones: in its place the phone's symbol and name.
"""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QFont, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from i18n import tr
from ui.phone_source import PhoneState
from ui.touch.icons import symbol_icon, symbol_pixmap
from ui.touch.theme import DARK, THEMES, Theme
from ui.touch.widgets import ElidedLabel, Marquee, set_role

PANEL_RADIUS = 16
PLACEHOLDER_SYMBOL = 160
PLACEHOLDER_NAME_PX = 28
TRACK_ICON = 32
PROGRESS_HEIGHT = 10
CHIP_ICON = QSize(26, 26)
CHIP_HEIGHT = 40


def source_chip() -> QPushButton:
    """The other source, one tap away: the phone while the station plays, the station
    while the phone plays. Lower than a chip of the station page, to fit the line of
    the heading."""
    chip = set_role(QPushButton(), "chip")
    chip.setIconSize(CHIP_ICON)
    chip.setStyleSheet(
        f"min-height: {CHIP_HEIGHT}px; max-height: {CHIP_HEIGHT}px;"
        f" border-radius: {CHIP_HEIGHT // 2}px; padding: 0px 18px 0px 14px;"
    )
    chip.hide()
    return chip


def set_chip(chip: QPushButton, symbol: str, text: str, theme: Theme) -> None:
    chip.setIcon(symbol_icon(symbol, theme.color("text"), CHIP_ICON))
    chip.setText(text)


def time_text(milliseconds: int) -> str:
    """ "1:42", "61:05"."""
    seconds = max(0, milliseconds) // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


def placeholder_pixmap(size: QSize, name: str, theme: Theme) -> QPixmap:
    """In the place of a cover: the phone's symbol and its name."""
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(theme.color("surface"))
    painter.drawRoundedRect(QRectF(0, 0, size.width(), size.height()), PANEL_RADIUS, PANEL_RADIUS)
    symbol = symbol_pixmap("phone", theme.color("muted"), PLACEHOLDER_SYMBOL)
    top = (size.height() - PLACEHOLDER_SYMBOL) // 2 - PLACEHOLDER_NAME_PX
    painter.drawPixmap((size.width() - PLACEHOLDER_SYMBOL) // 2, top, symbol)
    font = QFont()
    font.setPixelSize(PLACEHOLDER_NAME_PX)
    painter.setFont(font)
    painter.setPen(theme.color("muted"))
    painter.drawText(
        QRectF(0, top + PLACEHOLDER_SYMBOL + 24, size.width(), 2 * PLACEHOLDER_NAME_PX),
        Qt.AlignmentFlag.AlignCenter,
        name,
    )
    painter.end()
    return pixmap


def phone_logo(size: int, theme: Theme) -> QPixmap:
    """In the place of the station's logo: the phone on the accent colour."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(theme.color("accent"))
    painter.drawRoundedRect(QRectF(0, 0, size, size), PANEL_RADIUS, PANEL_RADIUS)
    symbol = symbol_pixmap("phone", theme.color("on_accent"), size // 2)
    painter.drawPixmap(size // 4, size // 4, symbol)
    painter.end()
    return pixmap


class ProgressBar(QWidget):
    """How far the track has played. Only shown: AVRCP in BlueZ cannot seek."""

    def __init__(self) -> None:
        super().__init__()
        self._theme = THEMES[DARK]
        self.share = 0.0
        self.setFixedHeight(PROGRESS_HEIGHT)

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.update()

    def set_share(self, share: float) -> None:
        share = max(0.0, min(1.0, share))
        if share != self.share:
            self.share = share
            self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        radius = PROGRESS_HEIGHT / 2
        painter.setBrush(self._theme.color("outline"))
        painter.drawRoundedRect(QRectF(self.rect()), radius, radius)
        if self.share > 0:
            painter.setBrush(self._theme.color("accent"))
            filled = QRectF(0, 0, max(PROGRESS_HEIGHT, self.width() * self.share), self.height())
            painter.drawRoundedRect(filled, radius, radius)


class TrackCard(QWidget):
    """In the place of the programme card: the album, whether paused, and the progress
    with the time played and the time left."""

    def __init__(self) -> None:
        super().__init__()
        set_role(self, "panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._icon = QLabel()
        self._icon.setFixedSize(TRACK_ICON, TRACK_ICON)
        self.album = set_role(ElidedLabel(), "large")
        self.detail = set_role(QLabel(), "muted")
        self.bar = ProgressBar()
        self.elapsed = set_role(QLabel(), "small")
        self.left = set_role(QLabel(), "small")
        self.left.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout = QGridLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(6)
        layout.addWidget(self._icon, 0, 0, 2, 1, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.album, 0, 1, 1, 2)
        layout.addWidget(self.detail, 1, 1, 1, 2)
        layout.addWidget(self.bar, 2, 1, 1, 2)
        layout.addWidget(self.elapsed, 3, 1)
        layout.addWidget(self.left, 3, 2)
        layout.setColumnStretch(1, 1)
        self._theme = THEMES[DARK]
        self._playing = False

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.bar.apply_theme(theme)
        self._show_icon()

    def show_state(self, state: PhoneState) -> None:
        player = state.player
        self._playing = state.playing
        self._show_icon()
        album = "" if player is None else player.album
        self.album.setText(album)
        self.album.setVisible(bool(album))
        self.detail.setText("" if state.playing else tr("Paused"))
        self.detail.setVisible(not state.playing)
        self.show_position(state)

    def show_position(self, state: PhoneState) -> None:
        player = state.player
        duration = None if player is None else player.duration_ms
        timed = duration is not None
        for widget in (self.bar, self.elapsed, self.left):
            widget.setVisible(timed)
        if not timed:
            return
        position = state.position_ms()
        self.bar.set_share(position / duration)
        # In whole seconds, played and left adding up to the length, as players show it.
        played = position // 1000
        self.elapsed.setText(time_text(played * 1000))
        self.left.setText("−" + time_text((duration // 1000 - played) * 1000))

    def _show_icon(self) -> None:
        symbol = "play" if self._playing else "pause"
        self._icon.setPixmap(symbol_pixmap(symbol, self._theme.color("accent"), TRACK_ICON))


class PhonePanel(QWidget):
    """In the place of slide and station column of the radio page while the phone is the
    source; `back` is the chip to the station."""

    def __init__(self, slide_size: QSize, logo_size: int, details_width: int) -> None:
        super().__init__()
        set_role(self, "transparent")
        self._slide_size = slide_size
        self._logo_size = logo_size
        self._theme = THEMES[DARK]
        self._state: PhoneState | None = None
        self._station = ""
        # The name and the scheme the placeholder was drawn for.
        self._placeholder: tuple[str, str] | None = None

        self._slide = set_role(QLabel(), "slide")
        self._slide.setFixedSize(slide_size)
        self._slide.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._heading = set_role(ElidedLabel(), "heading")
        self._heading.setText(tr("Smartphone"))
        self.back = source_chip()
        heading = QHBoxLayout()
        heading.setSpacing(12)
        heading.addWidget(self._heading, stretch=1)
        heading.addWidget(self.back)

        self._logo = QLabel()
        self._logo.setFixedSize(logo_size, logo_size)
        self._name = set_role(QLabel(), "title")
        self._name.setWordWrap(True)
        self._codec = set_role(QLabel(), "muted")
        names = QVBoxLayout()
        names.setSpacing(4)
        names.addStretch()
        names.addWidget(self._name)
        names.addWidget(self._codec)
        names.addStretch()
        header = QHBoxLayout()
        header.setSpacing(16)
        header.addWidget(self._logo)
        header.addLayout(names, stretch=1)

        self._title = set_role(Marquee(), "large")
        self._artist = set_role(QLabel(), "muted")
        self._artist.setWordWrap(True)
        self.card = TrackCard()
        self._background = set_role(QLabel(), "muted")
        self._background.setWordWrap(True)

        details = QWidget()
        details.setFixedWidth(details_width)
        column = QVBoxLayout(details)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)
        top = QVBoxLayout()
        top.setSpacing(8)
        top.addLayout(heading)
        top.addLayout(header)
        column.addLayout(top)
        labels = QVBoxLayout()
        labels.setSpacing(4)
        labels.addWidget(self._title)
        labels.addWidget(self._artist)
        column.addLayout(labels)
        column.addStretch(1)
        column.addWidget(self.card)
        column.addWidget(self._background)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 24, 0, 16)
        layout.setSpacing(32)
        layout.addWidget(self._slide, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(details)

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.card.apply_theme(theme)
        self._logo.setPixmap(phone_logo(self._logo_size, theme))
        set_chip(self.back, "radio", self._station, theme)
        if self._state is not None:
            self.show_state(self._state, self._station, self._background.text())

    def show_state(self, state: PhoneState, station: str, background: str) -> None:
        """`station`: the name for the chip back; `background`: the line beneath."""
        self._state = state
        self._station = station
        drawn = (state.name, self._theme.key)
        if drawn != self._placeholder:
            self._placeholder = drawn
            self._slide.setPixmap(placeholder_pixmap(self._slide_size, state.name, self._theme))
        self._name.setText(state.name)
        self._codec.setText(
            tr("Bluetooth · {codec}").format(codec=state.codec) if state.codec else "Bluetooth"
        )
        player = state.player
        title = "" if player is None else player.title
        self._title.setText(title or (tr("Playing") if state.playing else tr("Paused")))
        artist = "" if player is None else player.artist
        self._artist.setText(artist)
        self._artist.setVisible(bool(artist))
        self.card.show_state(state)
        self._background.setText(background)
        self._background.setVisible(bool(background))
        set_chip(self.back, "radio", station, self._theme)
        self.back.setVisible(bool(station))

    def tick(self) -> None:
        """The progress, while the track plays."""
        if self._state is not None and self._state.playing:
            self.card.show_position(self._state)
