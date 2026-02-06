# Binaric Cant

Acoustic data modem with multiple personalities.

## Profiles

| Profile | Modulation | Sound | Throughput |
|---------|------------|-------|------------|
| LITURGY | 8-FSK | Organ + Jazz | ~1 char/s |
| CHANT | 8-FSK | Rhodes piano | ~2 char/s |
| MACHINE | 8-FSK | Modem tones | ~1 char/s |
| MODEM | DQPSK | Dial-up screech | ~32 char/s |

## Usage

```python
from binaric_cant_modem import Cant

# Encode and play through speakers, record from mic, decode
cant = Cant('MODEM')
result = cant.acoustic_roundtrip("Hello World")
print(result['decoded'])
```

## Requirements

- numpy
- sounddevice (for acoustic I/O)

## CLI

```bash
# Live acoustic test
python binaric_cant_modem.py

# File-based test (no mic)
python binaric_cant_modem.py --file

# Single message
python binaric_cant_modem.py --single "message" --profile MODEM
```
