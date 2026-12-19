# Changelog

All notable changes to the radio. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow
[Semantic Versioning](https://semver.org/). Each version is also published as a
[release on GitHub](https://github.com/rtoenniges/dab-radio/releases).

## [Unreleased]

### Fixed

- Desktop: The traffic map shows the road network again

## [1.7.2] - 2026-12-04

### Fixed

- install.sh: Phones no longer connect to the radio as to a hands-free kit, which
  showed a rough battery level for them and could send their calls to the radio

## [1.7.1] - 2026-12-04

### Fixed

- Touch UI: Switching from the station to the phone no longer plays a moment at full
  volume through Bluetooth headphones

## [1.7.0] - 2026-12-04

### Added

- Touch UI: A phone paired over Bluetooth plays to the radio, through its volume,
  equalizer and output
- Touch UI: While a phone plays, the radio page shows the phone with title, artist,
  album and progress, and its buttons pause, play and skip on the phone
- Touch UI: While a phone plays, the volume slider is the phone's own volume and follows
  its keys; the station keeps its volume
- Touch UI: A phone that starts to play takes over; choosing a station, the chip on the
  radio page or the phone disconnecting gives the station back
- Touch UI: Announcements and emergency warnings pause the phone, which plays on
  afterwards
- Touch UI: Phones pair from their side: **Visible to phones** under Settings ›
  Bluetooth makes the radio visible for three minutes, as “DAB+ Radio”
- Touch UI: A phone pairing asks over every page, with the number to compare on phone
  and radio
- install.sh: A phone's audio goes to the radio instead of straight to the loudspeaker
- install.sh: The radio's Bluetooth adapter has the class of a loudspeaker, so that
  phones list it among the audio devices

### Changed

- install.sh: Bluetooth audio uses SBC both ways, to phones and headphones alike, which
  keeps a phone's stream from breaking off
- Touch UI: Pairing a phone from the radio asks to compare its number as well

## [1.6.1] - 2026-11-20

### Changed

- Linux: Markedly less CPU load while receiving
- Reception, scan: Less computing time for the signal processing, most with an RTL-SDR
  stick

## [1.6.0] - 2026-11-17

### Added

- Emergency warnings (ASA, ETSI TS 104 089): The radio plays the warnings of the
  ensemble received that concern the listener's location, over every station, once
  they are switched on
- Emergency warnings: A warning carried in another ensemble is heard there, and the radio
  returns afterwards
- Emergency warnings: Warnings play at a volume of their own, also when muted
- Touch UI: A dialog shows the warning playing, with buttons to end it or to skip the
  repeats or the rest of its incident
- Touch UI: The menu bar shows whether warnings reach the radio on the ensemble received
- Touch UI: Settings › Audio has a card for the warnings: on/off, the location code
  (from the location or entered) and the alarm volume
- Desktop: A box shows the warning playing, with the same buttons
- MQTT: A section for the emergency warnings: the warning playing, those signalled and
  whether the ensemble takes part
- MQTT: Emergency warnings on or off, alarm volume, location code and ending a warning,
  also as entities for Home Assistant

## [1.5.3] - 2026-11-01

### Fixed

- Reception, scan: A narrow interferer in the band no longer causes audio dropouts and
  missing service information

## [1.5.2] - 2026-10-31

### Fixed

- Reception, scan: Ensembles next to stronger neighbouring channels are received instead of
  never locking

## [1.5.1] - 2026-10-29

### Fixed

- DL Plus: A title or artist at the end of the text no longer goes missing on stations
  that tag it a character too long

## [1.5.0] - 2026-10-18

### Added

- Signal: The impulse response marks the transmitter behind each path by its TII, and
  tells a reflection of a transmitter from a further transmitter
- Signal: Transmitters too weak for the TII detection are found at their path in the
  impulse response
- Touch UI, Desktop: The list of transmitters shows the delay of each transmitter, its
  ID in the colour of its marks

### Fixed

- Touch UI: The rows of the traffic messages and the flow could be squeezed together
  until one was opened

## [1.4.1] - 2026-10-16

### Changed

- Touch UI: The card "Radio page" in the display settings is now called "Details"

### Fixed

- Touch UI: The first swipe from the traffic map to the messages or the flow stalled

## [1.4.0] - 2026-10-16

### Changed

- Devices: The RSPduo is one device; its tuner is a setting of its own
- MQTT: The device names the tuner of the RSPduo, e.g. "RSPduo(2)"

### Fixed

- MQTT: The device changed only with the next start of reception

## [1.3.1] - 2026-10-16

### Fixed

- Touch UI: Stations page layout jumped during the first scan

## [1.3.0] - 2026-10-16

### Changed

- Touch UI: Settings as a list of categories, each with its current state
- Touch UI: Settings grouped on cards, with a short explanation under each
- Touch UI: Choices open in a sheet; switches are toggles
- Touch UI: One row applies both recording delays to all stations
- Touch UI: "Back" from the equalizer and recordings returns to the settings

### Fixed

- install.sh: Boot splash failed on a fresh Raspberry Pi OS Lite
- install.sh: Qt media backend was missing libxrandr2

## [1.2.0] - 2026-10-15

### Added

- Devices: New device RTL_TCP, an RTL-SDR stick on another computer served by rtl_tcp
- RTL_TCP: Host and port on both surfaces; gain, AGC and ppm as with a local stick
- RTL_TCP: Large receive buffer, so the audio keeps playing through short load peaks

## [1.1.1] - 2026-10-15

### Fixed

- Audio: Loud noise after the audio buffer dropped a backlog

## [1.1.0] - 2026-10-15

### Added

- Windows: `native/build_codecs.ps1` builds the audio decoders (FAAD2, mpg123) from source

## [1.0.0] - 2026-10-14

The first public release.

### Added

- Reception: RTL-SDR stick and SDRplay RSPduo, scan of all Band III channels
- Signal: The whole decoding chain in Python, every step shown
- Audio: DAB+ and DAB, five-band equalizer for all stations or per station
- Data services: Slideshow, Dynamic Label with DL Plus, programme guide, Journaline
- Data services: Announcements, also from other ensembles
- Data services: ARD TPEG traffic messages and GEPOS GNSS corrections
- Touch UI: Raspberry Pi with the Touch Display 2, set up by `pi/install.sh`
- Touch UI: Wi-Fi and Bluetooth headphones set up on the screen
- Touch UI: Recording of the last titles to a USB drive, with a lossless cutter
- Touch UI: Dark and light theme, boot splash
- MQTT: Remote control with Home Assistant discovery and notifications
- Desktop: Window for signal analysis
- Languages: English and German

[Unreleased]: https://github.com/rtoenniges/dab-radio/compare/v1.7.2...HEAD
[1.7.2]: https://github.com/rtoenniges/dab-radio/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/rtoenniges/dab-radio/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/rtoenniges/dab-radio/compare/v1.6.1...v1.7.0
[1.6.1]: https://github.com/rtoenniges/dab-radio/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/rtoenniges/dab-radio/compare/v1.5.3...v1.6.0
[1.5.3]: https://github.com/rtoenniges/dab-radio/compare/v1.5.2...v1.5.3
[1.5.2]: https://github.com/rtoenniges/dab-radio/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/rtoenniges/dab-radio/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/rtoenniges/dab-radio/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/rtoenniges/dab-radio/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/rtoenniges/dab-radio/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/rtoenniges/dab-radio/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/rtoenniges/dab-radio/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/rtoenniges/dab-radio/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/rtoenniges/dab-radio/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/rtoenniges/dab-radio/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/rtoenniges/dab-radio/releases/tag/v1.0.0
