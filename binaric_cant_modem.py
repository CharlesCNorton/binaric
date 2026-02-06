#!/usr/bin/env python3
"""
BINARIC CANT — Acoustic Data Liturgy

A low-baud acoustic modem in which the protocol framing is classical
organ music and the data payload is jazz piano. The data is real.
The music is real. They are the same signal.

Architecture
────────────
  Layer       Function              Sound
  ─────       ────────              ─────
  Protocol    Frame sync/delimit    Organ chords (classical, invariant)
  Calibrate   Channel estimation    Ascending scale (invariant)
  Header      Message metadata      Rhodes melody (low entropy)
  Payload     Message content       Rhodes melody (high entropy = jazz)
  CRC         Error detection       Rhodes melody (short coda)

Speed Profiles
──────────────
  Profile     Baud    Guard   Protocol    Character
  ───────     ────    ─────   ────────    ─────────
  LITURGY     3       25ms    Full        Human-oriented. Every note sings.
  CHANT       10      10ms    Shortened   Brisk recitation. Still tonal.
  MACHINE     20      5ms     Minimal     Dense tone stream. Machine-optimal.

  At 20 baud (MACHINE), the lowest data tone (E4, 330 Hz) still gets
  ~15 full cycles per symbol — more than enough for FFT discrimination.
  The pentatonic guarantee holds: even at speed, it's consonant noise.

Physical (varies by profile)
────────
  Modulation    8-FSK on A minor pentatonic
  FEC           Hamming(7,4) with block interleaving
  Detection     CRC-8 (polynomial 0x07)
  Frame sync    FFT cross-correlation against calibration template

Requires: numpy
"""

import numpy as np
import wave
import sys
import os
import time
import threading
from dataclasses import dataclass

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False


# ─────────────────────────────────────────────────────────────
# Speed profiles
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Profile:
    name: str
    baud: float          # symbols per second
    guard: float         # inter-symbol silence (seconds)
    protocol_beats: dict # beat counts for protocol sections
    description: str

    @property
    def sym_dur(self):
        return 1.0 / self.baud

    @property
    def tone_dur(self):
        return self.sym_dur - self.guard

    @property
    def sym_samples(self):
        return int(SR * self.sym_dur)

    @property
    def tone_samples(self):
        return int(SR * self.tone_dur)

    @property
    def raw_bps(self):
        return self.baud * BITS_PER_SYM

    @property
    def net_bps(self):
        return self.raw_bps * 4 / 7  # Hamming(7,4) rate

    @property
    def bytes_per_sec(self):
        return self.net_bps / 8


PROFILES = {}

def _register(*args, **kwargs):
    p = Profile(*args, **kwargs)
    PROFILES[p.name] = p
    return p

# LITURGY: The art piece. Every note sings. Human listening experience.
LITURGY = _register(
    name='LITURGY',
    baud=3,
    guard=0.025,
    protocol_beats={
        'introit': [(True, 2), (True, 2), (True, 2), (True, 3), (None, 1)],
        'amen':    [(True, 3), (True, 4)],
    },
    description='Full liturgical tempo. Human-oriented.',
)

# CHANT: Practical acoustic modem. Musical but robust.
# Slower than original, longer tones, heavier FEC via symbol repetition.
CHANT = _register(
    name='CHANT',
    baud=5,           # slower: 200ms symbols
    guard=0.030,      # longer guard for acoustic reverb
    protocol_beats={
        'introit': [(True, 1), (True, 1), (True, 2)],  # abbreviated I-IV-I
        'amen':    [(True, 2)],                         # single closing chord
    },
    description='Acoustic-robust. Musical but practical.',
)

# MACHINE: Raw data pipe. No musicality. Brute-force redundancy.
# Pure sine tones, slower for acoustic, heavy repetition.
MACHINE = _register(
    name='MACHINE',
    baud=15,          # 67ms symbols
    guard=0.010,      # 10ms guard for acoustic
    protocol_beats={
        'introit': [],  # no ceremony
        'amen':    [],  # no ceremony
    },
    description='Raw throughput. No musicality.',
)

# Symbol repetition for MACHINE mode (majority voting)
MACHINE_REPEATS = 7  # each symbol sent 7x, decoded by majority vote

# MODEM: Literal dial-up modem. DQPSK on 1800 Hz carrier.
# Sounds like picking up a phone during data transfer.
# 300 baud @ 2 bits/symbol = 600 bps raw, ~36 chars/sec after FEC.
MODEM = _register(
    name='MODEM',
    baud=300,         # 3.3ms symbols - reliable for all message lengths
    guard=0.0,        # no guard - continuous carrier
    protocol_beats={
        'introit': [],
        'amen':    [],
    },
    description='Literal modem. DQPSK. 300 baud.',
)

# MODEM parameters
MODEM_CARRIER = 1800      # Hz - classic modem carrier
MODEM_BITS_PER_SYM = 2    # DQPSK: 4 phases = 2 bits/symbol

# MODEM2: 8-DPSK modem - 3 bits/symbol, constant amplitude
# More robust than QAM for acoustic channel
MODEM2 = _register(
    name='MODEM2',
    baud=200,         # 200 baud x 3 bits = 600 bps raw
    guard=0.0,
    protocol_beats={'introit': [], 'amen': []},
    description='8-DPSK modem. 200 baud x 3 bits = 600 bps.',
)

MODEM2_CARRIER = 1800
MODEM2_BITS_PER_SYM = 3   # 8-PSK: 8 phases = 3 bits/symbol


# ─────────────────────────────────────────────────────────────
# Physical constants (profile-independent)
# ─────────────────────────────────────────────────────────────

SR            = 44100
BITS_PER_SYM  = 3                    # 8-FSK → 3 bits per symbol

# ─────────────────────────────────────────────────────────────
# Codebooks
# ─────────────────────────────────────────────────────────────

# MUSICAL: 8-FSK on A minor pentatonic (two octaves)
# Every permutation is consonant. Random data → listenable jazz.
TONES_MUSICAL = np.array([
    329.63,    # E4   symbol 000
    392.00,    # G4   symbol 001
    440.00,    # A4   symbol 010
    523.25,    # C5   symbol 011
    587.33,    # D5   symbol 100
    659.25,    # E5   symbol 101
    783.99,    # G5   symbol 110
    880.00,    # A5   symbol 111
])

# MACHINE: 8-FSK with optimal spacing for detection
# Wide, evenly-spaced frequencies. Sounds like a modem.
# 200 Hz spacing from 400-1800 Hz for maximum discrimination.
TONES_MACHINE = np.array([
    400,       # symbol 000
    600,       # symbol 001
    800,       # symbol 010
    1000,      # symbol 011
    1200,      # symbol 100
    1400,      # symbol 101
    1600,      # symbol 110
    1800,      # symbol 111
])

# Default (used by LITURGY/CHANT)
TONES = TONES_MUSICAL

# Protocol register — organ voice, lower octave
_P = {
    'C3': 130.81,  'E3': 164.81,  'F3': 174.61,
    'G3': 196.00,  'A3': 220.00,  'Bb3': 233.08,
    'C4': 261.63,  'D4': 293.66,  'E4': 329.63,
}


# ─────────────────────────────────────────────────────────────
# Synthesis
# ─────────────────────────────────────────────────────────────

def _t(dur):
    """Time vector."""
    return np.linspace(0, dur, int(SR * dur), endpoint=False)


def _env(sig, a=0.008, d=0.03, s_lev=0.75, r=0.04):
    """ADSR envelope."""
    n = len(sig)
    an = max(1, int(a * SR))
    dn = max(1, int(d * SR))
    rn = max(1, int(r * SR))
    sn = max(0, n - an - dn - rn)
    e = np.concatenate([
        np.linspace(0, 1, an),
        np.linspace(1, s_lev, dn),
        np.full(sn, s_lev),
        np.linspace(s_lev, 0, rn),
    ])
    if len(e) < n:
        e = np.concatenate([e, np.zeros(n - len(e))])
    return sig * e[:n]


def organ(freq, dur, amp=0.25):
    """Additive synthesis — fundamental + 5 harmonics. Pipe organ character."""
    t = _t(dur)
    weights = [0.45, 0.25, 0.13, 0.08, 0.05, 0.04]
    sig = sum(w * np.sin(2 * np.pi * freq * h * t)
              for h, w in enumerate(weights, 1))
    return amp * sig


def rhodes(freq, dur, amp=0.28):
    """FM synthesis with exponential decay. Electric piano character.

    Decay is calibrated so the signal retains ~20% amplitude at 80%
    of the tone duration — enough energy for the Goertzel detector
    at any symbol rate.
    """
    t = _t(dur)
    # -ln(0.2) / 0.8 ≈ 2.01: signal at 20% amplitude at 80% of duration
    decay_rate = 2.0
    mod = 0.55 * np.sin(2 * np.pi * freq * 2.0 * t)
    sig = np.sin(2 * np.pi * freq * t + mod)
    decay = np.exp(-decay_rate * t / max(dur, 0.001))
    return amp * sig * decay


def pure_tone(freq, dur, amp=0.35):
    """Pure sine wave. No harmonics, no decay. Machine-optimal."""
    t = _t(dur)
    return amp * np.sin(2 * np.pi * freq * t)


# ─────────────────────────────────────────────────────────────
# MODEM: DQPSK modulation (literal dial-up modem sound)
# ─────────────────────────────────────────────────────────────

def _dpsk_modulate(bits, carrier_freq=MODEM_CARRIER, baud=100, sr=SR):
    """
    DQPSK modulation. Encodes bit pairs as phase changes.

    Returns continuous carrier with phase modulation - the classic
    modem screech sound.
    """
    # Pad to even number of bits
    bits = list(bits)
    if len(bits) % 2:
        bits.append(0)

    sym_samples = int(sr / baud)

    # Phase changes for dibits: 00->0, 01->90, 11->180, 10->270
    phase_map = {
        (0, 0): 0,
        (0, 1): np.pi / 2,
        (1, 1): np.pi,
        (1, 0): 3 * np.pi / 2,
    }

    # Build continuous phase array
    current_phase = 0
    audio = []

    for i in range(0, len(bits), 2):
        dibit = (bits[i], bits[i + 1])
        delta = phase_map[dibit]
        current_phase = (current_phase + delta) % (2 * np.pi)

        # Generate symbol with this phase (use cos for I/Q alignment)
        t = np.arange(sym_samples) / sr
        symbol = 0.4 * np.cos(2 * np.pi * carrier_freq * t + current_phase)
        audio.append(symbol)

    if not audio:
        return np.array([], dtype=np.float64)

    return np.concatenate(audio)


def _dpsk_demodulate(audio, carrier_freq=MODEM_CARRIER, baud=100, sr=SR):
    """
    DQPSK demodulation. Detects phase changes between symbols.

    Returns list of bits.
    """
    sym_samples = int(sr / baud)
    n_symbols = len(audio) // sym_samples

    if n_symbols < 2:
        return []

    # Extract phase of each symbol using coherent detection
    phases = []
    for i in range(n_symbols):
        start = i * sym_samples
        end = start + sym_samples
        chunk = audio[start:end]

        if len(chunk) < sym_samples:
            break

        # Correlate with I and Q carriers
        t = np.arange(len(chunk)) / sr
        I = np.sum(chunk * np.cos(2 * np.pi * carrier_freq * t))
        Q = np.sum(chunk * np.sin(2 * np.pi * carrier_freq * t))

        phase = np.arctan2(Q, I)
        phases.append(phase)

    # Decode differential phases
    # Note: phase detection is inverted due to cos(wt+phi) convention
    # so we negate the delta to match transmit phases
    bits = []
    for i in range(1, len(phases)):
        delta = (-(phases[i] - phases[i - 1])) % (2 * np.pi)

        # Quantize to nearest quadrant (must match modulation mapping)
        # 00->0°, 01->90°, 11->180°, 10->270°
        if delta < np.pi / 4 or delta >= 7 * np.pi / 4:
            bits.extend([0, 0])  # 0°
        elif delta < 3 * np.pi / 4:
            bits.extend([0, 1])  # 90°
        elif delta < 5 * np.pi / 4:
            bits.extend([1, 1])  # 180°
        else:
            bits.extend([1, 0])  # 270°

    return bits


# ─────────────────────────────────────────────────────────────
# MODEM2: 8-DPSK (Differential 8-PSK)
# 3 bits/symbol, constant amplitude, 8 phase states
# ─────────────────────────────────────────────────────────────

# 8-PSK phase mapping with Gray coding
# 3 bits -> phase delta (in units of pi/4)
_8PSK_PHASE_MAP = {
    (0, 0, 0): 0,           # 0°
    (0, 0, 1): 1,           # 45°
    (0, 1, 1): 2,           # 90°
    (0, 1, 0): 3,           # 135°
    (1, 1, 0): 4,           # 180°
    (1, 1, 1): 5,           # 225°
    (1, 0, 1): 6,           # 270°
    (1, 0, 0): 7,           # 315°
}

_8PSK_PHASE_RMAP = {v: k for k, v in _8PSK_PHASE_MAP.items()}


def _8dpsk_modulate(bits, carrier_freq=MODEM2_CARRIER, baud=400, sr=SR):
    """
    8-DPSK modulation. 3 bits per symbol, constant amplitude.
    Differential encoding for robustness.
    """
    bits = list(bits)
    # Pad to multiple of 3
    while len(bits) % 3:
        bits.append(0)

    sym_samples = int(sr / baud)
    current_phase = 0
    audio = []

    for i in range(0, len(bits), 3):
        tribits = tuple(bits[i:i+3])
        delta = _8PSK_PHASE_MAP.get(tribits, 0)
        current_phase = (current_phase + delta) % 8

        # Generate symbol
        phase_rad = current_phase * np.pi / 4
        t = np.arange(sym_samples) / sr
        symbol = 0.4 * np.cos(2*np.pi*carrier_freq*t + phase_rad)
        audio.append(symbol)

    if not audio:
        return np.array([], dtype=np.float64)

    return np.concatenate(audio)


def _8dpsk_demodulate(audio, carrier_freq=MODEM2_CARRIER, baud=400, sr=SR):
    """
    8-DPSK demodulation. Detects phase changes between symbols.
    """
    sym_samples = int(sr / baud)
    n_symbols = len(audio) // sym_samples

    if n_symbols < 2:
        return []

    # Detect phase of each symbol
    phases = []
    t = np.arange(sym_samples) / sr

    for i in range(n_symbols):
        start = i * sym_samples
        chunk = audio[start:start + sym_samples]
        if len(chunk) < sym_samples:
            break

        I = np.sum(chunk * np.cos(2*np.pi*carrier_freq*t))
        Q = np.sum(chunk * np.sin(2*np.pi*carrier_freq*t))
        phase = np.arctan2(Q, I)
        phases.append(phase)

    # Decode differential phases
    bits = []
    for i in range(1, len(phases)):
        delta = (-(phases[i] - phases[i-1])) % (2*np.pi)

        # Quantize to nearest pi/4 (8 states)
        state = int(round(delta / (np.pi/4))) % 8

        # Look up bits
        tribits = _8PSK_PHASE_RMAP.get(state, (0,0,0))
        bits.extend(tribits)

    return bits


def _modem2_preamble(duration=0.2, sr=SR):
    """Training sequence: FM chirp for sync."""
    t = np.arange(int(sr * duration)) / sr
    f0, f1 = 1400, 2200
    chirp = 0.4 * np.sin(2*np.pi * (f0 + (f1-f0)*t/(2*duration)) * t)
    return chirp


class _Modem2Codec:
    """
    8-DPSK modem: 3 bits/symbol, constant amplitude.
    More robust than QAM for acoustic channel.
    """

    def __init__(self, baud=400):
        self.baud = baud
        self.carrier = MODEM2_CARRIER
        self.sym_samples = int(SR / baud)
        self.preamble = _modem2_preamble()
        self.fec = Hamming74()

    def encode(self, message):
        """Message string -> audio array."""
        raw = message.encode('utf-8')
        n = len(raw)

        header_bits = _bytes2bits([n])
        payload_bits = _bytes2bits(raw)
        crc = _crc8(raw)
        crc_bits = _bytes2bits([crc])

        all_bits = header_bits + payload_bits + crc_bits
        coded = self.fec.encode(all_bits)

        # Reference symbol (3 zero bits)
        coded = [0, 0, 0] + coded

        data_audio = _8dpsk_modulate(coded, self.carrier, self.baud)
        audio = np.concatenate([self.preamble, data_audio])

        meta = {
            'msg_len': n,
            'n_bits': len(all_bits),
            'baud': self.baud,
            'modulation': '8-DPSK',
            'duration': len(audio) / SR,
        }

        return audio, meta

    def _find_preamble(self, audio):
        """Cross-correlate to find preamble."""
        n, m = len(audio), len(self.preamble)
        if n < m:
            return 0

        size = 1
        while size < n + m - 1:
            size <<= 1

        fa = np.fft.rfft(audio, size)
        fp = np.fft.rfft(self.preamble, size)
        corr = np.fft.irfft(fa * np.conj(fp), size)[:n - m + 1]

        search_end = min(len(corr), int(SR * 2))
        return int(np.argmax(np.abs(corr[:search_end])))

    def decode(self, audio):
        """Audio array -> (message_string, crc_ok)."""
        preamble_start = self._find_preamble(audio)
        data_start = preamble_start + len(self.preamble)

        data_audio = audio[data_start:]
        bits = _8dpsk_demodulate(data_audio, self.carrier, self.baud)

        if len(bits) < 8:
            return '', False

        coded_bits = bits
        decoded = self.fec.decode(coded_bits, len(coded_bits) * 4 // 7)

        if len(decoded) < 8:
            return '', False

        msg_len = 0
        for b in decoded[:8]:
            msg_len = (msg_len << 1) | b

        if msg_len > 255 or msg_len < 0:
            return '', False

        payload_bits = decoded[8:8 + msg_len * 8]
        if len(payload_bits) < msg_len * 8:
            payload_bits = list(payload_bits) + [0] * (msg_len * 8 - len(payload_bits))

        msg_bytes = _bits2bytes(payload_bits)[:msg_len]

        crc_start = 8 + msg_len * 8
        crc_bits = decoded[crc_start:crc_start + 8]
        if len(crc_bits) < 8:
            crc_bits = list(crc_bits) + [0] * (8 - len(crc_bits))

        rx_crc = 0
        for b in crc_bits:
            rx_crc = (rx_crc << 1) | b

        expected = _crc8(msg_bytes)
        crc_ok = (rx_crc == expected)

        return msg_bytes.decode('utf-8', errors='replace'), crc_ok


def _modem_preamble(duration=0.15, sr=SR):
    """
    Modem preamble: FM chirp for sync detection.
    Classic dial-up handshake screech.
    """
    t = np.arange(int(sr * duration)) / sr
    # Chirp from 1200 to 2400 Hz
    f0, f1 = 1200, 2400
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * duration))
    return 0.4 * np.sin(phase)


class _ModemCodec:
    """
    Literal dial-up modem. DQPSK modulation on 1800 Hz carrier.
    100 baud = 200 bps raw. Sounds like picking up a phone during data.
    """

    def __init__(self, baud=100):
        self.baud = baud
        self.carrier = MODEM_CARRIER
        self.sym_samples = int(SR / baud)
        self.preamble = _modem_preamble()
        self.fec = Hamming74()

    def encode(self, message):
        """Message string -> audio array."""
        raw = message.encode('utf-8')
        n = len(raw)

        # Header: 1 byte length
        header_bits = _bytes2bits([n])

        # Payload
        payload_bits = _bytes2bits(raw)

        # CRC
        crc = _crc8(raw)
        crc_bits = _bytes2bits([crc])

        # Apply FEC
        all_bits = header_bits + payload_bits + crc_bits
        coded = self.fec.encode(all_bits)

        # Need a reference symbol at start for differential decoding
        # Add 2 zero bits (one symbol) as reference
        coded = [0, 0] + coded

        # Modulate
        data_audio = _dpsk_modulate(coded, self.carrier, self.baud)

        # Assemble: preamble + data
        audio = np.concatenate([self.preamble, data_audio])

        meta = {
            'msg_len': n,
            'n_bits': len(all_bits),
            'n_coded': len(coded),
            'baud': self.baud,
            'duration': len(audio) / SR,
        }

        return audio, meta

    def _find_preamble(self, audio):
        """Cross-correlate to find preamble start."""
        n, m = len(audio), len(self.preamble)
        if n < m:
            return 0

        # FFT cross-correlation
        size = 1
        while size < n + m - 1:
            size <<= 1

        fa = np.fft.rfft(audio, size)
        fp = np.fft.rfft(self.preamble, size)
        corr = np.fft.irfft(fa * np.conj(fp), size)[:n - m + 1]

        # Search first 2 seconds
        search_end = min(len(corr), int(SR * 2))
        return int(np.argmax(np.abs(corr[:search_end])))

    def decode(self, audio):
        """Audio array -> (message_string, crc_ok)."""
        # Find preamble
        preamble_start = self._find_preamble(audio)
        data_start = preamble_start + len(self.preamble)

        # Demodulate
        data_audio = audio[data_start:]
        bits = _dpsk_demodulate(data_audio, self.carrier, self.baud)

        if len(bits) < 16:  # Minimum: reference + header
            return '', False

        # Skip reference symbol (first 2 bits already consumed by differential)
        # Decode FEC
        coded_bits = bits
        decoded = self.fec.decode(coded_bits, len(coded_bits) * 4 // 7)

        if len(decoded) < 8:
            return '', False

        # Extract header
        msg_len = 0
        for b in decoded[:8]:
            msg_len = (msg_len << 1) | b

        if msg_len > 255 or msg_len < 0:
            return '', False

        # Extract payload
        payload_bits = decoded[8:8 + msg_len * 8]
        if len(payload_bits) < msg_len * 8:
            payload_bits.extend([0] * (msg_len * 8 - len(payload_bits)))

        msg_bytes = _bits2bytes(payload_bits)[:msg_len]

        # Extract and verify CRC
        crc_start = 8 + msg_len * 8
        crc_bits = decoded[crc_start:crc_start + 8]
        if len(crc_bits) < 8:
            crc_bits.extend([0] * (8 - len(crc_bits)))

        rx_crc = 0
        for b in crc_bits:
            rx_crc = (rx_crc << 1) | b

        expected = _crc8(msg_bytes)
        crc_ok = (rx_crc == expected)

        return msg_bytes.decode('utf-8', errors='replace'), crc_ok


def _chord(freqs, dur, amp=0.22):
    """Organ chord."""
    sig = sum(organ(f, dur, amp / len(freqs)) for f in freqs)
    # Scale envelope to duration
    r = min(0.12, dur * 0.15)
    a = min(0.03, dur * 0.05)
    d = min(0.06, dur * 0.1)
    return _env(sig, a=a, d=d, s_lev=0.7, r=r)


def _silence(dur):
    return np.zeros(max(0, int(SR * dur)))


# ─────────────────────────────────────────────────────────────
# Protocol chord voicings
# ─────────────────────────────────────────────────────────────

_I       = lambda: [_P['C3'], _P['E3'], _P['G3']]
_IV      = lambda: [_P['F3'], _P['A3'], _P['C4']]
_V7      = lambda: [_P['G3'], _P['Bb3'], _P['D4']]
_IVmaj7  = lambda: [_P['F3'], _P['A3'], _P['C4'], _P['E4']]

# Full liturgical chord sequences (selected per profile)
_INTROIT_CHORDS = [_I, _IV, _V7, _I]
_AMEN_CHORDS    = [_IVmaj7, _I]


# ─────────────────────────────────────────────────────────────
# Hamming(7,4) — single-error-correcting code
# ─────────────────────────────────────────────────────────────

class Hamming74:
    """
    Systematic Hamming(7,4).

    Codeword layout (1-indexed):
      [p1, p2, d0, p4, d1, d2, d3]

    p1 covers positions {1,3,5,7}
    p2 covers positions {2,3,6,7}
    p4 covers positions {4,5,6,7}

    Corrects any single-bit error per 7-bit block.
    """

    @staticmethod
    def _enc(d):
        p0 = d[0] ^ d[1] ^ d[3]
        p1 = d[0] ^ d[2] ^ d[3]
        p2 = d[1] ^ d[2] ^ d[3]
        return [p0, p1, d[0], p2, d[1], d[2], d[3]]

    @staticmethod
    def _dec(r):
        r = list(r)
        s0 = r[0] ^ r[2] ^ r[4] ^ r[6]
        s1 = r[1] ^ r[2] ^ r[5] ^ r[6]
        s2 = r[3] ^ r[4] ^ r[5] ^ r[6]
        syn = s0 + s1 * 2 + s2 * 4
        if 0 < syn <= 7:
            r[syn - 1] ^= 1
        return [r[2], r[4], r[5], r[6]]

    def encode(self, bits):
        """Encode bit list. Pads input to multiple of 4."""
        b = list(bits)
        while len(b) % 4:
            b.append(0)
        out = []
        for i in range(0, len(b), 4):
            out.extend(self._enc(b[i:i+4]))
        return out

    def decode(self, bits, n_data=None):
        """Decode bit list with error correction. Trims to n_data bits."""
        out = []
        for i in range(0, len(bits) - 6, 7):
            out.extend(self._dec(bits[i:i+7]))
        if n_data is not None:
            out = out[:n_data]
        return out


# ─────────────────────────────────────────────────────────────
# Block interleaver
# ─────────────────────────────────────────────────────────────

def _interleave(bits, block=7):
    n = len(bits)
    rows = max(1, (n + block - 1) // block)
    pad = list(bits) + [0] * (rows * block - n)
    mat = [pad[i:i+block] for i in range(0, len(pad), block)]
    out = []
    for c in range(block):
        for r in range(rows):
            out.append(mat[r][c])
    return out, n


def _deinterleave(bits, orig_n, block=7):
    rows = max(1, (orig_n + block - 1) // block)
    mat = [[0] * block for _ in range(rows)]
    idx = 0
    for c in range(block):
        for r in range(rows):
            if idx < len(bits):
                mat[r][c] = bits[idx]
                idx += 1
    flat = []
    for row in mat:
        flat.extend(row)
    return flat[:orig_n]


# ─────────────────────────────────────────────────────────────
# CRC-8 (polynomial x^8 + x^2 + x + 1)
# ─────────────────────────────────────────────────────────────

def _crc8(data, poly=0x07):
    crc = 0x00
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


# ─────────────────────────────────────────────────────────────
# Bit / byte / symbol conversions
# ─────────────────────────────────────────────────────────────

def _bytes2bits(data):
    out = []
    for b in data:
        for i in range(7, -1, -1):
            out.append((b >> i) & 1)
    return out


def _bits2bytes(bits):
    out = []
    for i in range(0, len(bits), 8):
        chunk = bits[i:i+8]
        while len(chunk) < 8:
            chunk.append(0)
        v = 0
        for b in chunk:
            v = (v << 1) | b
        out.append(v)
    return bytes(out)


def _bits2syms(bits):
    b = list(bits)
    while len(b) % BITS_PER_SYM:
        b.append(0)
    syms = []
    for i in range(0, len(b), BITS_PER_SYM):
        v = 0
        for bit in b[i:i+BITS_PER_SYM]:
            v = (v << 1) | bit
        syms.append(v)
    return syms


def _syms2bits(syms):
    out = []
    for s in syms:
        for i in range(BITS_PER_SYM - 1, -1, -1):
            out.append((s >> i) & 1)
    return out


# ─────────────────────────────────────────────────────────────
# Encoder: message → symbol sequences
# ─────────────────────────────────────────────────────────────

class _Encoder:
    def __init__(self):
        self.fec = Hamming74()

    def _pack(self, raw_bytes):
        """Bytes → FEC → interleave → symbols."""
        bits = _bytes2bits(raw_bytes)
        coded = self.fec.encode(bits)
        interleaved, coded_n = _interleave(coded)
        return _bits2syms(interleaved), coded_n, len(bits)

    def encode(self, msg_bytes):
        """
        Returns (header_syms, payload_syms, crc_syms, metadata).

        Header: 12 data bits (8 length + 4 flags) → 7 symbols
        Payload: variable
        CRC: 8 data bits → 5 symbols
        """
        n = len(msg_bytes)
        if n > 255:
            raise ValueError(f'message too long ({n} bytes, max 255)')

        # Header
        hdr_bits = _bytes2bits([n]) + [0, 0, 0, 1]   # flag 0 = FEC on
        hdr_coded = self.fec.encode(hdr_bits)
        hdr_il, hdr_cn = _interleave(hdr_coded)
        hdr_syms = _bits2syms(hdr_il)

        # Payload
        if n > 0:
            pay_syms, pay_cn, pay_db = self._pack(msg_bytes)
        else:
            pay_syms, pay_cn, pay_db = [], 0, 0

        # CRC
        crc_val = _crc8(msg_bytes)
        crc_coded = self.fec.encode(_bytes2bits([crc_val]))
        crc_il, crc_cn = _interleave(crc_coded)
        crc_syms = _bits2syms(crc_il)

        meta = {
            'msg_len': n,
            'hdr_coded_n': hdr_cn,
            'pay_coded_n': pay_cn,
            'pay_data_bits': pay_db,
            'crc_coded_n': crc_cn,
        }
        return hdr_syms, pay_syms, crc_syms, meta


# ─────────────────────────────────────────────────────────────
# Modulator: symbols → audio (profile-aware)
# ─────────────────────────────────────────────────────────────

class _Modulator:

    def __init__(self, profile):
        self.p = profile
        self.is_machine = (profile.name == 'MACHINE')
        self.tones = TONES_MACHINE if self.is_machine else TONES_MUSICAL

    def _sym_audio(self, sym):
        """One data symbol -> tone + guard silence."""
        freq = self.tones[sym]
        dur = self.p.tone_dur

        if self.is_machine:
            # Pure sine, minimal envelope
            tone = pure_tone(freq, dur)
            # Sharp on/off with tiny ramp to avoid clicks
            ramp = min(int(SR * 0.001), len(tone) // 4)
            if ramp > 0:
                tone[:ramp] *= np.linspace(0, 1, ramp)
                tone[-ramp:] *= np.linspace(1, 0, ramp)
        else:
            # Rhodes with envelope
            tone = rhodes(freq, dur)
            a = min(0.005, dur * 0.05)
            d = min(0.02, dur * 0.1)
            r = min(0.04, dur * 0.3, self.p.guard * 0.7)
            tone = _env(tone, a=a, d=d, s_lev=0.6, r=r)

        g = _silence(self.p.guard)
        return np.concatenate([tone, g])

    def data_audio(self, syms, apply_repeats=False):
        """Symbol list -> concatenated audio.

        If apply_repeats=True and MACHINE mode, each symbol is sent
        MACHINE_REPEATS times for majority voting.
        """
        if not syms:
            return np.array([], dtype=np.float64)

        if apply_repeats and self.is_machine:
            # Repeat each symbol for redundancy
            expanded = []
            for s in syms:
                expanded.extend([s] * MACHINE_REPEATS)
            syms = expanded

        return np.concatenate([self._sym_audio(s) for s in syms])

    def protocol_audio(self, section_key):
        """
        Chord pattern -> audio, using profile's beat map.
        Returns empty array if no protocol defined (MACHINE mode).
        """
        beat_map = self.p.protocol_beats[section_key]
        if not beat_map:
            return np.array([], dtype=np.float64)

        if section_key == 'introit':
            chord_fns = _INTROIT_CHORDS
        else:
            chord_fns = _AMEN_CHORDS

        parts = []
        for i, (active, beats) in enumerate(beat_map):
            dur = self.p.sym_dur * beats
            if active is None or not active:
                parts.append(_silence(dur))
            else:
                chord_fn = chord_fns[i % len(chord_fns)]
                parts.append(_chord(chord_fn(), dur))

        if not parts:
            return np.array([], dtype=np.float64)
        return np.concatenate(parts)

    def calibration_audio(self):
        """All 8 tones ascending. Sync marker + channel estimation."""
        # For MACHINE, calibration also uses repetition
        if self.is_machine:
            cal_syms = []
            for s in range(8):
                cal_syms.extend([s] * MACHINE_REPEATS)
            return self.data_audio(cal_syms, apply_repeats=False)
        return self.data_audio(list(range(8)))

    def render(self, hdr_syms, pay_syms, crc_syms):
        """Full frame -> (audio, section_map)."""
        sections = []
        parts = []

        def _add(name, audio):
            if len(audio) > 0:
                off = sum(len(p) for p in parts)
                sections.append((name, off, len(audio)))
                parts.append(audio)

        _add('INTROIT',      self.protocol_audio('introit'))
        _add('CALIBRATION',  self.calibration_audio())
        _add('HEADER',       self.data_audio(hdr_syms, apply_repeats=self.is_machine))
        _add('PAYLOAD',      self.data_audio(pay_syms, apply_repeats=self.is_machine))
        _add('CRC',          self.data_audio(crc_syms, apply_repeats=self.is_machine))
        _add('AMEN',         self.protocol_audio('amen'))

        return np.concatenate(parts), sections


# ─────────────────────────────────────────────────────────────
# Demodulator: audio → symbols → message (profile-aware)
# ─────────────────────────────────────────────────────────────

class _Demodulator:

    def __init__(self, profile):
        self.p = profile
        self.fec = Hamming74()
        self.is_machine = (profile.name == 'MACHINE')
        self.repeats = MACHINE_REPEATS if self.is_machine else 1
        self.tones = TONES_MACHINE if self.is_machine else TONES_MUSICAL
        self._mod = _Modulator(profile)
        self._cal_template = self._mod.calibration_audio()
        # Expected INTROIT duration in samples (for search window)
        introit_beats = sum(b for _, b in self.p.protocol_beats['introit']) if self.p.protocol_beats['introit'] else 0
        self._introit_samples = int(introit_beats * self.p.sym_dur * SR)
        # Calibration length (8 symbols, possibly repeated)
        self._cal_syms = 8 * self.repeats
        # Window for tone analysis
        self._window = np.hanning(self.p.tone_samples)

    # --- Frame synchronization ---

    def _find_cal(self, audio, search_offset=0):
        """
        Normalized cross-correlation to locate calibration sequence.

        search_offset: additional samples to add to expected position
                       (e.g., for pre-padding in acoustic tests)

        Search window is constrained around the expected INTROIT length
        plus any offset, to avoid false peaks.
        """
        tmpl = self._cal_template
        n, m = len(audio), len(tmpl)
        if n < m:
            return 0
        size = 1
        while size < n + m - 1:
            size <<= 1
        fa = np.fft.rfft(audio, size)
        ft = np.fft.rfft(tmpl, size)
        corr = np.fft.irfft(fa * np.conj(ft), size)[:n - m + 1]

        # For acoustic channel: search a wide window (first 2 seconds)
        # This accounts for variable pre-pad, acoustic delay, etc.
        # For file-based tests, could narrow this, but wide search is robust.
        expect = self._introit_samples + search_offset
        tolerance = max(int(SR * 1.5), self.p.sym_samples * 10)  # 1.5s or 10 symbols
        lo = 0  # start from beginning
        hi = min(len(corr), expect + tolerance)
        return lo + int(np.argmax(np.abs(corr[lo:hi])))

    # --- Symbol detection ---

    def _detect(self, samples):
        """
        Sample window -> symbol index.

        Uses matched DFT at exact tone frequencies (Goertzel-style).
        More robust than bin-lookup at short symbol durations where
        FFT bin spacing approaches tone spacing.
        """
        tone = samples[:self.p.tone_samples]
        if len(tone) < self.p.tone_samples:
            tone = np.concatenate([tone, np.zeros(self.p.tone_samples - len(tone))])
        windowed = tone * self._window
        t = np.arange(len(windowed)) / SR
        # Compute DFT magnitude at each exact tone frequency
        mags = []
        for freq in self.tones:
            # Complex exponential at exact frequency
            ref = np.exp(-2j * np.pi * freq * t)
            mags.append(abs(np.dot(windowed, ref)))
        return int(np.argmax(mags))

    def _detect_n(self, audio, offset, n):
        """Decode n consecutive symbols starting at sample offset."""
        syms = []
        for i in range(n):
            start = offset + i * self.p.sym_samples
            end = start + self.p.sym_samples
            if end > len(audio):
                break
            syms.append(self._detect(audio[start:end]))
        return syms

    def _detect_n_voted(self, audio, offset, n_logical):
        """
        Decode n_logical symbols with majority voting.

        For MACHINE mode: reads n_logical * MACHINE_REPEATS raw symbols,
        groups them, and returns majority vote for each group.
        For other modes: just calls _detect_n directly.

        Returns (voted_symbols, raw_symbol_count).
        """
        if not self.is_machine:
            syms = self._detect_n(audio, offset, n_logical)
            return syms, n_logical

        # Read raw repeated symbols
        n_raw = n_logical * self.repeats
        raw_syms = self._detect_n(audio, offset, n_raw)

        # Majority vote in groups
        voted = []
        for i in range(0, len(raw_syms), self.repeats):
            group = raw_syms[i:i + self.repeats]
            if group:
                # Count occurrences, pick most common
                counts = {}
                for s in group:
                    counts[s] = counts.get(s, 0) + 1
                winner = max(counts, key=counts.get)
                voted.append(winner)

        return voted, n_raw

    # --- Decode pipeline ---

    def demodulate(self, audio):
        """
        Full audio -> (message_bytes, crc_ok, msg_len, cal_ok).
        """
        # Locate frame
        cal_start = self._find_cal(audio)

        # Verify calibration (with repetition for MACHINE)
        cal_raw = self._detect_n(audio, cal_start, self._cal_syms)
        if self.is_machine:
            # Majority vote on calibration too
            cal_voted = []
            for i in range(0, len(cal_raw), self.repeats):
                group = cal_raw[i:i + self.repeats]
                if group:
                    counts = {}
                    for s in group:
                        counts[s] = counts.get(s, 0) + 1
                    cal_voted.append(max(counts, key=counts.get))
            cal_ok = (cal_voted == list(range(8)))
        else:
            cal_ok = (cal_raw == list(range(8)))

        # Header: 12 data bits -> 3 Hamming blocks -> 21 coded -> 7 symbols
        hdr_offset = cal_start + self._cal_syms * self.p.sym_samples
        hdr_syms, hdr_raw_n = self._detect_n_voted(audio, hdr_offset, 7)
        hdr_bits = _syms2bits(hdr_syms)[:21]
        hdr_deil = _deinterleave(hdr_bits, 21)
        hdr_data = self.fec.decode(hdr_deil, 12)

        msg_len = 0
        for b in hdr_data[:8]:
            msg_len = (msg_len << 1) | b
        flags = 0
        for b in hdr_data[8:12]:
            flags = (flags << 1) | b

        # Payload
        if msg_len > 0:
            n_data_bits = msg_len * 8
            n_nib = (n_data_bits + 3) // 4
            n_coded = n_nib * 7
            n_sym = (n_coded + BITS_PER_SYM - 1) // BITS_PER_SYM

            pay_offset = hdr_offset + hdr_raw_n * self.p.sym_samples
            pay_syms, pay_raw_n = self._detect_n_voted(audio, pay_offset, n_sym)
            pay_bits = _syms2bits(pay_syms)[:n_coded]
            pay_deil = _deinterleave(pay_bits, n_coded)
            pay_data = self.fec.decode(pay_deil, n_data_bits)
            msg_bytes = _bits2bytes(pay_data)[:msg_len]
            crc_offset = pay_offset + pay_raw_n * self.p.sym_samples
        else:
            pay_raw_n = 0
            crc_offset = hdr_offset + hdr_raw_n * self.p.sym_samples
            msg_bytes = b''

        # CRC: 8 data bits -> 2 Hamming blocks -> 14 coded -> 5 symbols
        crc_syms, _ = self._detect_n_voted(audio, crc_offset, 5)
        crc_bits = _syms2bits(crc_syms)[:14]
        crc_deil = _deinterleave(crc_bits, 14)
        crc_data = self.fec.decode(crc_deil, 8)
        rx_crc = 0
        for b in crc_data:
            rx_crc = (rx_crc << 1) | b

        expected = _crc8(msg_bytes)
        crc_ok = (rx_crc == expected)

        return msg_bytes, crc_ok, msg_len, cal_ok


# ─────────────────────────────────────────────────────────────
# Channel simulation
# ─────────────────────────────────────────────────────────────

def _add_noise(audio, snr_db):
    """Additive white Gaussian noise at given SNR (dB)."""
    sig_pow = np.mean(audio ** 2) + 1e-12
    noise_pow = sig_pow / (10 ** (snr_db / 10.0))
    noise = np.random.normal(0, np.sqrt(noise_pow), len(audio))
    return audio + noise


# ─────────────────────────────────────────────────────────────
# WAV I/O
# ─────────────────────────────────────────────────────────────

def _write_wav(path, audio):
    a = np.clip(audio, -1.0, 1.0)
    pcm = (a * 32767).astype(np.int16)
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _read_wav(path):
    with wave.open(path, 'r') as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32767.0


def _play(path):
    if sys.platform == 'darwin':
        os.system(f'afplay "{path}"')
    elif sys.platform == 'linux':
        os.system(f'aplay "{path}" 2>/dev/null || paplay "{path}" 2>/dev/null')
    elif sys.platform == 'win32':
        os.system(f'start "" "{path}"')
    else:
        print(f'  (play {path} manually)')


# ─────────────────────────────────────────────────────────────
# Live acoustic I/O (microphone + speakers)
# ─────────────────────────────────────────────────────────────

def _play_live(audio, sr=SR):
    """Play audio through speakers, blocking."""
    if not HAS_SOUNDDEVICE:
        raise RuntimeError('sounddevice not installed')
    sd.play(audio.astype(np.float32), sr)
    sd.wait()


def _record_live(duration, sr=SR):
    """Record from microphone for given duration. Returns float64 array."""
    if not HAS_SOUNDDEVICE:
        raise RuntimeError('sounddevice not installed')
    n_samples = int(duration * sr)
    recording = sd.rec(n_samples, samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    return recording.flatten().astype(np.float64)


def _play_and_record(audio, sr=SR, pre_pad=0.3, post_pad=0.5, gain=3.0):
    """
    Play audio through speakers while recording from microphone.

    Uses sounddevice.playrec for proper simultaneous I/O.
    Adds silence padding before/after the signal.
    gain: amplitude multiplier for playback (default 3.0 for laptop speakers)
    Returns recorded audio (includes padding).
    """
    if not HAS_SOUNDDEVICE:
        raise RuntimeError('sounddevice not installed')

    # Build padded playback buffer with gain boost
    pre_silence = np.zeros(int(pre_pad * sr), dtype=np.float32)
    post_silence = np.zeros(int(post_pad * sr), dtype=np.float32)
    boosted = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
    padded_audio = np.concatenate([
        pre_silence,
        boosted,
        post_silence
    ])

    # Simultaneous play + record
    recorded = sd.playrec(
        padded_audio.reshape(-1, 1),  # shape (n, 1) for mono output
        samplerate=sr,
        channels=1,
        dtype='float32'
    )
    sd.wait()

    return recorded.flatten().astype(np.float64)


# ─────────────────────────────────────────────────────────────
# Cant — top-level orchestrator
# ─────────────────────────────────────────────────────────────

class Cant:
    """
    Binaric Cant.

    Encode a UTF-8 message into audio.
    Decode audio back into the message.

    Profiles:
      LITURGY - Organ + jazz. Art piece.
      CHANT   - Rhodes. Practical acoustic.
      MACHINE - FSK modem tones. Robust.
      MODEM   - DQPSK. Literal dial-up screech. Fast.
    """

    def __init__(self, profile=None):
        if profile is None:
            profile = LITURGY
        elif isinstance(profile, str):
            profile = PROFILES[profile.upper()]
        self.profile = profile
        self.is_modem = (profile.name == 'MODEM')
        self.is_modem2 = (profile.name == 'MODEM2')

        if self.is_modem:
            self._codec = _ModemCodec(baud=profile.baud)
        elif self.is_modem2:
            self._codec = _Modem2Codec(baud=profile.baud)
        else:
            self._enc = _Encoder()
            self._mod = _Modulator(profile)
            self._dem = _Demodulator(profile)

    def encode(self, message):
        """String -> (audio_array, section_map, metadata)."""
        if self.is_modem or self.is_modem2:
            audio, meta = self._codec.encode(message)
            sections = [('MODEM_DATA', 0, len(audio))]
            meta['profile'] = self.profile.name
            return audio, sections, meta

        raw = message.encode('utf-8')
        hdr, pay, crc, meta = self._enc.encode(raw)
        audio, sections = self._mod.render(hdr, pay, crc)
        meta['header_syms'] = hdr
        meta['payload_syms'] = pay
        meta['crc_syms'] = crc
        meta['profile'] = self.profile.name
        return audio, sections, meta

    def decode(self, audio):
        """Audio array -> (message_string, crc_ok, cal_ok)."""
        if self.is_modem or self.is_modem2:
            msg, crc_ok = self._codec.decode(audio)
            return msg, crc_ok, True  # No calibration in MODEM modes

        raw, crc_ok, msg_len, cal_ok = self._dem.demodulate(audio)
        return raw.decode('utf-8', errors='replace'), crc_ok, cal_ok

    def roundtrip(self, message, path, snr_db=None):
        """Encode → [noise] → WAV → read → decode. Returns results dict."""
        audio, sections, meta = self.encode(message)

        if snr_db is not None:
            tx_audio = _add_noise(audio, snr_db)
        else:
            tx_audio = audio.copy()

        _write_wav(path, tx_audio)
        rx_audio = _read_wav(path)
        decoded, crc_ok, cal_ok = self.decode(rx_audio)

        return {
            'message':  message,
            'decoded':  decoded,
            'match':    decoded == message,
            'crc_ok':   crc_ok,
            'cal_ok':   cal_ok,
            'snr_db':   snr_db,
            'sections': sections,
            'meta':     meta,
            'path':     path,
            'duration': len(audio) / SR,
            'profile':  self.profile.name,
        }

    def acoustic_roundtrip(self, message, save_path=None):
        """
        Encode → play through speakers → record from microphone → decode.

        Real acoustic channel test. Returns results dict.
        Optionally saves recorded audio to save_path for analysis.
        """
        if not HAS_SOUNDDEVICE:
            raise RuntimeError('sounddevice not installed — pip install sounddevice')

        audio, sections, meta = self.encode(message)
        duration = len(audio) / SR

        print(f'  TX: "{message}" ({duration:.2f}s)')
        print(f'  Playing through speakers + recording from mic...')

        # Play and record with padding for acoustic delay
        rx_audio = _play_and_record(audio, pre_pad=0.4, post_pad=0.6)

        # Save recording if requested
        if save_path:
            _write_wav(save_path, rx_audio)
            print(f'  Saved recording: {save_path}')

        # Decode
        decoded, crc_ok, cal_ok = self.decode(rx_audio)

        return {
            'message':  message,
            'decoded':  decoded,
            'match':    decoded == message,
            'crc_ok':   crc_ok,
            'cal_ok':   cal_ok,
            'channel':  'acoustic',
            'sections': sections,
            'meta':     meta,
            'path':     save_path,
            'duration': duration,
            'profile':  self.profile.name,
            'rx_samples': len(rx_audio),
        }


# ─────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────

def _fmt_section(name, n_samples):
    return f'  {name:<16s} {n_samples/SR:>6.2f}s'


def _report(result):
    dec = result['decoded']
    ok  = result['match']
    crc = result['crc_ok']
    cal = result['cal_ok']
    snr = result['snr_db']
    dur = result['duration']
    path = result['path']
    prof = result['profile']

    print()
    for name, off, n in result['sections']:
        print(_fmt_section(name, n))
    print(f'  {"TOTAL":<16s} {dur:>6.2f}s')
    print(f'  -> {path}  [{prof}]')
    print()

    tag = 'OK' if ok else 'MISMATCH'
    crc_tag = 'OK' if crc else 'FAIL'
    cal_tag = 'OK' if cal else '~'

    print(f'  Decode: "{dec}"')
    print(f'  Match: {tag}  CRC: {crc_tag}  Cal: {cal_tag}', end='')
    if snr is not None:
        print(f'  SNR: {snr} dB', end='')
    print()


def demo_file():
    """Original file-based demo (no microphone)."""
    msg = 'Ave Omnissiah'
    msg2 = 'The Machine God protects'

    print()
    print('=' * 60)
    print('  BINARIC CANT - Acoustic Data Liturgy (FILE MODE)')
    print('=' * 60)
    print()
    print('  Speed profiles:')
    for p in [LITURGY, CHANT, MACHINE]:
        print(f'    {p.name:<10s}  {p.baud:>2.0f} baud  '
              f'raw {p.raw_bps:>2.0f} bps  '
              f'net ~{p.net_bps:.0f} bps  '
              f'~{p.bytes_per_sec:.1f} B/s')
    print()
    print('  All profiles: 8-FSK pentatonic / Hamming(7,4) / CRC-8')
    print('  Detection: Goertzel matched filter (exact-frequency DFT)')
    print('=' * 60)

    results = []

    for prof in [LITURGY, CHANT, MACHINE]:
        cant = Cant(prof)

        print()
        print('-' * 60)
        print(f'  {prof.name}: "{msg}" (clean)')
        print('-' * 60)
        r = cant.roundtrip(msg, f'cant_{prof.name.lower()}_clean.wav')
        _report(r)
        results.append(r)

    # Noise resilience demo: MACHINE at -10 dB (noise 10x signal power)
    cant_fast = Cant(MACHINE)
    print()
    print('-' * 60)
    print(f'  MACHINE: "{msg}" (SNR -10 dB - noise 10x signal)')
    print('-' * 60)
    r = cant_fast.roundtrip(msg, 'cant_machine_buried.wav', snr_db=-10)
    _report(r)
    results.append(r)

    # Different message at machine speed
    print()
    print('-' * 60)
    print(f'  MACHINE: "{msg2}" (clean)')
    print('-' * 60)
    r = cant_fast.roundtrip(msg2, 'cant_machine_msg2.wav')
    _report(r)
    results.append(r)

    # --- Summary ---
    print()
    print('=' * 60)
    print('  VERIFICATION')
    print('=' * 60)
    all_ok = all(r['match'] and r['crc_ok'] for r in results)
    for r in results:
        snr_str = f' SNR {r["snr_db"]}dB' if r.get('snr_db') else ' clean'
        status = 'OK' if r['match'] and r['crc_ok'] else 'FAIL'
        print(f'  {status} [{r["profile"]:<8s}] "{r["message"]}"{snr_str}'
              f'  ({r["duration"]:.1f}s)')
    print()

    # Speedup summary
    lit_dur = results[0]['duration']
    mac_dur = results[2]['duration']
    print(f'  LITURGY -> MACHINE: {lit_dur:.1f}s -> {mac_dur:.1f}s'
          f'  ({lit_dur/mac_dur:.1f}x speedup)')
    print()

    if all_ok:
        print('  All transmissions decoded correctly.')
    else:
        print('  Some transmissions failed.')
    print()


def demo():
    """Live acoustic demo - speakers -> microphone -> decode."""
    msg = 'Ave Omnissiah'

    print()
    print('=' * 60)
    print('  BINARIC CANT - Live Acoustic Test')
    print('=' * 60)
    print()

    if not HAS_SOUNDDEVICE:
        print('  ERROR: sounddevice not installed')
        print('  Run: pip install sounddevice')
        return

    # List audio devices
    print('  Audio devices:')
    try:
        devices = sd.query_devices()
        default_in = sd.query_devices(kind='input')
        default_out = sd.query_devices(kind='output')
        print(f'    Input:  {default_in["name"]}')
        print(f'    Output: {default_out["name"]}')
    except Exception as e:
        print(f'    Error querying devices: {e}')
        return

    print()
    print('  Speed profiles:')
    for p in [LITURGY, CHANT, MACHINE]:
        print(f'    {p.name:<10s}  {p.baud:>2.0f} baud  ~{p.bytes_per_sec:.1f} B/s')
    print()
    print('  Channel: LIVE ACOUSTIC (speakers -> air -> microphone)')
    print('=' * 60)

    results = []

    # Test each profile
    for prof in [LITURGY, CHANT, MACHINE]:
        cant = Cant(prof)

        print()
        print('-' * 60)
        print(f'  {prof.name}: "{msg}"')
        print('-' * 60)

        save_path = f'cant_{prof.name.lower()}_acoustic.wav'
        r = cant.acoustic_roundtrip(msg, save_path=save_path)
        _report(r)
        results.append(r)

        # Small pause between tests
        time.sleep(0.5)

    # --- Summary ---
    print()
    print('=' * 60)
    print('  ACOUSTIC VERIFICATION')
    print('=' * 60)
    all_ok = all(r['match'] and r['crc_ok'] for r in results)
    for r in results:
        status = 'OK' if r['match'] and r['crc_ok'] else 'FAIL'
        cal_status = 'OK' if r['cal_ok'] else '~'
        print(f'  {status} [{r["profile"]:<8s}] TX: "{r["message"]}"')
        print(f'              RX: "{r["decoded"]}"  cal:{cal_status}')
    print()

    if all_ok:
        print('  All acoustic transmissions decoded correctly.')
    else:
        print('  Some transmissions failed - check mic/speaker levels.')
    print()


def demo_single(message=None, profile='CHANT'):
    """Single acoustic transmission for quick testing."""
    if message is None:
        message = 'Test'

    print()
    print(f'  BINARIC CANT - Single TX [{profile}]')
    print('-' * 40)

    cant = Cant(profile)
    r = cant.acoustic_roundtrip(message, save_path='cant_single.wav')

    print()
    print(f'  TX: "{r["message"]}"')
    print(f'  RX: "{r["decoded"]}"')
    print(f'  Match: {"OK" if r["match"] else "FAIL"}  '
          f'CRC: {"OK" if r["crc_ok"] else "FAIL"}  '
          f'Cal: {"OK" if r["cal_ok"] else "~"}')
    print()

    return r


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Binaric Cant — Acoustic Data Liturgy')
    parser.add_argument('--file', action='store_true', help='File-based test (no mic)')
    parser.add_argument('--single', type=str, metavar='MSG', help='Single transmission test')
    parser.add_argument('--profile', type=str, default='CHANT',
                        choices=['LITURGY', 'CHANT', 'MACHINE'],
                        help='Speed profile for --single')
    args = parser.parse_args()

    if args.file:
        demo_file()
    elif args.single:
        demo_single(args.single, args.profile)
    else:
        demo()
