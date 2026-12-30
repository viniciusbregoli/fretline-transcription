"""Write monophonic tab playback as a Standard MIDI File with pitch wheel events."""

import struct


def variable_length(value):
    data = [value & 0x7f]
    value >>= 7
    while value:
        data.append(0x80 | (value & 0x7f))
        value >>= 7
    return bytes(reversed(data))


def performance(data):
    """Use 500 ticks per quarter at 120 BPM for millisecond timing."""
    track = bytearray()
    previous = 0

    def emit(tick, *message):
        nonlocal previous
        if tick < previous:
            raise ValueError("Events must be in time order")
        track.extend(variable_length(tick - previous))
        track.extend(message)
        previous = tick

    emit(0, 0xff, 0x51, 3, 7, 0xa1, 0x20)
    emit(0, 0xc0, 25)
    # RPN 0 selects pitch wheel sensitivity. Allow four semitones in either direction.
    for control, value in [(101, 0), (100, 0), (6, 4), (38, 0), (101, 127), (100, 127)]:
        emit(0, 0xb0, control, value)

    notes = data["notes"]
    hop = data["hop"]
    for i, note in enumerate(notes):
        start = note["t"]
        end = notes[i + 1]["t"] if i + 1 < len(notes) else data["duration"]
        midi = note["midi"]
        emit(round(1000 * start), 0x90, midi, 92)
        for frame in range(round(start / hop) + 2, round(end / hop) - 1):
            pitch = data["pitch"][frame]
            if pitch is None or abs(pitch - midi) > 4:
                continue
            wheel = min(16383, round(8192 + (pitch - midi) * 2048))
            emit(round(1000 * frame * hop), 0xe0, wheel & 127, wheel >> 7)
        emit(round(1000 * end), 0x80, midi, 0)
        emit(round(1000 * end), 0xe0, 0, 64)
    emit(previous, 0xff, 0x2f, 0)
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 500) + b"MTrk" + struct.pack(">I", len(track)) + track
