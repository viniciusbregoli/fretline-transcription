"""Export guitar notes as a Standard MIDI File with pitch wheel events."""

import struct


def variable_length(value):
    if value < 0:
        raise ValueError("Negative MIDI time")
    data = [value & 0x7f]
    value >>= 7
    while value:
        data.append(0x80 | (value & 0x7f))
        value >>= 7
    return bytes(reversed(data))


def pitch_wheel(channel, offset, span):
    wheel = min(16383, max(0, round(8192 + offset * 8192 / span)))
    return bytes([0xe0 + channel, wheel & 127, wheel >> 7])


def performance(data):
    """Use 500 ticks per quarter at 120 BPM for millisecond timing."""
    notes = data["notes"]
    hop = data["hop"]
    independent = bool(notes and "end" in notes[0])
    events = [(0, bytes([0xff, 0x51, 3, 7, 0xa1, 0x20]))]
    # A slide may span more than four frets. Keep finer wheel resolution on other strings.
    spans = [4] * (6 if independent else 1)
    if independent:
        for note in notes:
            if note.get("slide"):
                spans[note["string"] - 1] = 12
    for channel, span in enumerate(spans):
        events.append((0, bytes([0xc0 + channel, 25])))
        for control, value in [(101, 0), (100, 0), (6, span), (38, 0), (101, 127), (100, 127)]:
            events.append((0, bytes([0xb0 + channel, control, value])))

    for i, note in enumerate(notes):
        start = note["t"]
        end = note["end"] if independent else (notes[i + 1]["t"] if i + 1 < len(notes) else data["duration"])
        if end < start:
            raise ValueError("The note ends before its attack")
        channel = note["string"] - 1 if independent else 0
        midi = note["midi"]
        if note.get("prebend"):
            # Set the wheel before note-on or the attack starts on the unbent fret.
            raised = next((m - midi for m in note["curve"][1:9] if m is not None and abs(m - midi) <= 4),
                          note["prebend"] / 100)
            events.append((round(1000 * start), pitch_wheel(channel, raised, spans[channel])))
        events.append((round(1000 * start), bytes([0x90 + channel, midi, note.get("velocity", 92)])))
        first = round(start / hop)
        for frame in range(first + 2, round(end / hop) - 1):
            pitch = note["curve"][frame - first] if independent else data["pitch"][frame]
            if pitch is None or abs(pitch - midi) > (12 if note.get("slide") else 4):
                continue
            events.append((round(1000 * frame * hop), pitch_wheel(channel, pitch - midi, spans[channel])))
        events.append((round(1000 * end), bytes([0x80 + channel, midi, 0])))
        events.append((round(1000 * end), bytes([0xe0 + channel, 0, 64])))

    track = bytearray()
    previous = 0
    # Keep insertion order at ties so the reset precedes a new pick on the same string.
    for tick, message in sorted(events, key=lambda pair: pair[0]):
        track.extend(variable_length(tick - previous))
        track.extend(message)
        previous = tick
    track.extend([0, 0xff, 0x2f, 0])
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 500) + b"MTrk" + struct.pack(">I", len(track)) + track
