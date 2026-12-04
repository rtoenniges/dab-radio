"""What a phone plays to the radio over Bluetooth, as BlueZ tells it.

To a phone the radio is a Bluetooth loudspeaker. PipeWire registers the sink side of
A2DP with BlueZ and plays the stream a phone sends; `pi/50-dab-radio-bluetooth.conf`
sends it into a sink of its own (`audio.outputs.PHONE_SINK`), whose monitor the radio
reads (`audio.player.AudioPlayer.play_input`), for by default PipeWire plays it straight
to the default output, past the radio's player and its volume. BlueZ publishes the
stream as a transport
(`org.bluez.MediaTransport1`, the radio's side being the sink) with its codec and the
phone's volume, 0 to 127, which follows the phone's keys (AVRCP absolute volume).

AVRCP is the remote control: BlueZ publishes the phone's player (`org.bluez.MediaPlayer1`,
beneath the device) with its status, the track and the position, and takes Play, Pause,
Next and Previous for it. A change of status arrives within a fraction of a second; the
track brings title, artist, album and duration (a streaming app gives 1 of 1 as its
number, and a phone does not always name the app). The position comes only with a change
of status or track and with a seek, so it is counted on from the moment it came
(`PhonePlayer.position`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

MEDIA_PLAYER = "org.bluez.MediaPlayer1"
# On a device that offers AVRCP: which of its players is the one addressed (`Player`).
MEDIA_CONTROL = "org.bluez.MediaControl1"

PLAYING = "playing"
PAUSED = "paused"
# The state of a transport while audio flows; "pending" while the phone wants to start,
# "idle" otherwise.
ACTIVE = "active"
# The top of the phone's volume on the stream (AVRCP absolute volume).
VOLUME_MAX = 127
# What the player takes (`BluetoothManager.control_phone`).
COMMANDS = ("Play", "Pause", "Next", "Previous")

# The codecs of A2DP by the byte BlueZ gives; 255 is a vendor's, named by the vendor and
# codec ids at the start of the configuration (both little-endian).
_CODECS = {0: "SBC", 1: "MP3", 2: "AAC", 4: "ATRAC"}
VENDOR_CODEC = 0xFF
_VENDOR_CODECS = {
    (0x004F, 0x0001): "aptX",
    (0x00D7, 0x0024): "aptX HD",
    (0x000A, 0x0001): "FastStream",
    (0x012D, 0x00AA): "LDAC",
    (0x00E0, 0x0001): "Opus",
    (0x053A, 0x4C35): "LHDC",
}


def codec_name(codec: object, configuration: object) -> str:
    """The name of a transport's codec ("SBC", "aptX HD" …), "" where unknown."""
    try:
        number = int(codec)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return ""
    if number != VENDOR_CODEC:
        return _CODECS.get(number, "")
    try:
        data = bytes(configuration or b"")  # type: ignore[arg-type]
    except TypeError, ValueError:
        return ""
    if len(data) < 6:
        return ""
    vendor = int.from_bytes(data[0:4], "little")
    vendor_codec = int.from_bytes(data[4:6], "little")
    return _VENDOR_CODECS.get((vendor, vendor_codec), "")


@dataclass(frozen=True)
class PhonePlayer:
    """The player of a phone, as AVRCP tells it."""

    path: str  # "/org/bluez/hci0/dev_…/player0"
    device: str
    status: str = ""  # PLAYING, PAUSED, "stopped" …
    title: str = ""
    artist: str = ""
    album: str = ""
    duration_ms: int | None = None
    # The position as last reported, and when (`time.monotonic`).
    position_ms: int = 0
    position_at: float = 0.0

    @property
    def playing(self) -> bool:
        return self.status == PLAYING

    def position(self, now: float) -> int:
        """Where the track is at `now`, in ms: counted on from the last report while it
        plays, never past its end."""
        position = self.position_ms
        if self.playing:
            position += max(0, round((now - self.position_at) * 1000))
        if self.duration_ms:
            position = min(position, self.duration_ms)
        return position


def player_from_properties(path: str, properties: dict, now: float) -> PhonePlayer:
    """A player from the properties of its `org.bluez.MediaPlayer1`."""
    player = PhonePlayer(path=path, device=str(properties.get("Device", "")), position_at=now)
    return update_player(player, properties, now)


def update_player(player: PhonePlayer, changed: dict, now: float) -> PhonePlayer:
    """The player with the properties `changed` applied, at `now`."""
    fields: dict[str, object] = {}
    if "Status" in changed:
        # Counted from here on in the new status, should no position come with it.
        fields["status"] = str(changed["Status"])
        fields["position_ms"] = player.position(now)
        fields["position_at"] = now
    track = changed.get("Track")
    if isinstance(track, dict):
        fields["title"] = str(track.get("Title", "") or "")
        fields["artist"] = str(track.get("Artist", "") or "")
        fields["album"] = str(track.get("Album", "") or "")
        fields["duration_ms"] = _positive(track.get("Duration"))
    if "Position" in changed:
        fields["position_ms"] = _positive(changed["Position"]) or 0
        fields["position_at"] = now
    return replace(player, **fields) if fields else player  # type: ignore[arg-type]


@dataclass(frozen=True)
class PhoneStream:
    """The stream a phone sends to the radio (a transport of BlueZ on the sink side)."""

    path: str  # "/org/bluez/hci0/dev_…/fd12"; made anew whenever the phone starts anew
    device: str
    state: str = ""
    volume: int | None = None  # 0 to VOLUME_MAX, where the phone sets it
    codec: str = ""

    @property
    def active(self) -> bool:
        return self.state == ACTIVE


def stream_from_properties(path: str, properties: dict) -> PhoneStream:
    """A stream from the properties of its `org.bluez.MediaTransport1`."""
    stream = PhoneStream(path=path, device=str(properties.get("Device", "")))
    return update_stream(stream, properties)


def update_stream(stream: PhoneStream, changed: dict) -> PhoneStream:
    fields: dict[str, object] = {}
    if "State" in changed:
        fields["state"] = str(changed["State"])
    if "Volume" in changed:
        fields["volume"] = _volume(changed["Volume"])
    if "Codec" in changed or "Configuration" in changed:
        fields["codec"] = codec_name(changed.get("Codec"), changed.get("Configuration"))
    return replace(stream, **fields) if fields else stream  # type: ignore[arg-type]


def _positive(value: object) -> int | None:
    try:
        number = int(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    return number if number > 0 else None


def _volume(value: object) -> int | None:
    try:
        return max(0, min(VOLUME_MAX, int(value)))  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
