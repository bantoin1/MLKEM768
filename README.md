# MLKEM768

Power side-channel key recovery on the ML-KEM-768 base multiplication of
[mlkem-native](https://github.com/pq-code-package/mlkem-native) (portable C),
running on a SAM4S Arm Cortex-M4 (ChipWhisperer CW308) and measured with a
ChipWhisperer-Husky.

This repository contains the prebuilt target firmware and the attack code for the
CYB 5678 Cryptography project *Targeted Power Analysis of an ML-KEM-768
Implementation* (Brandon Antoine, Florida Institute of Technology, Fall 2026).

## Files

| File | What it is |
|---|---|
| `ml-kem-768-CW308_SAM4S.hex` | Prebuilt ML-KEM-768 firmware for the CW308 SAM4S target, with `trigger_high()` / `trigger_low()` around `mlk_polyvec_basemul_acc_montgomery_cached` in `indcpa.c`, so only the base multiplication is captured |
| `basemul_cpa.py` | Shared helpers (ciphertext decompression, NTT and multiplication cache as computed on the chip, Hamming weight, correlation, operand-leakage removal) and the first per-coefficient CPA attack |
| `basemul_joint.py` | The key-free joint CPA attack: ratio search, bit-group regression, and ghost resolution with anchor pairs |
| `basemul_joint_attack.ipynb` | Notebook that runs the joint attack on a capture, scores it against the known key, and plots where the key leaks |
| `finalCryptography.pdf` | Write-up of the method and results |

## Requirements

- ChipWhisperer-Husky (or another OpenADC scope) and a CW308 board with the SAM4S target
- ChipWhisperer Python software
- Python 3 with `numpy` and `matplotlib`

## 1. Load the firmware

The `.hex` file can be programmed directly; no firmware build is needed.

```python
import chipwhisperer as cw

scope = cw.scope()
target = cw.target(scope, cw.targets.SimpleSerial)
scope.default_setup()

cw.program_target(scope, cw.programmers.SAM4SProgrammer, "ml-kem-768-CW308_SAM4S.hex")
```

The firmware uses SimpleSerial v1.1. The captures in the paper used a 7.37 MHz
target clock and a gain of 15 dB (25 dB clipped the ADC).

## 2. Capture

Each capture sends a random 1088-byte ciphertext to the target, records one power
trace of 10,000 samples around the base multiplication, and keeps a fixed known key.
The attack expects a file `capture/capture.npz` with:

| Array | Shape | Content |
|---|---|---|
| `traces` | (N, 10000) | power traces |
| `cts` | (N, 1088) | the ciphertext sent for each trace |
| `skpv` | (3, 256) | the NTT-domain secret key, used **only** to score the result |

The trace files are not included in this repository because of their size.

## 3. Run the attack

Open `basemul_joint_attack.ipynb`, or run:

```python
import numpy as np
import basemul_joint as bj

d = np.load("capture/capture.npz")
results = bj.attack_all(d["traces"], d["cts"], n_pairs=27, poly=0)   # key-free

recovered = np.array([[r["a0"], r["a1"]] for r in results]).ravel()
truth = d["skpv"][0, :54]                                            # scoring only
print((recovered == truth).sum(), "/ 54 coefficients recovered")
```

The attack recovers the first 54 coefficients (27 pairs) of secret polynomial 0,
the part covered by a 10,000-sample trace.

## Results

| Attack | Capture | Recovered |
|---|---|---|
| Per-coefficient Hamming-weight CPA (`basemul_cpa.py`) | 30,000 traces | 23 / 54 |
| Joint CPA (`basemul_joint.py`) | first capture, 30,000 traces | 54 / 54 |
| Joint CPA | new capture, 10,000 traces | 42 / 54 |
| Joint CPA | new capture, 30,000 traces | 48 / 54 |

The joint attack on 10,000 traces took about 41 minutes.

## Limitations

- Only 54 of the 768 secret coefficients are covered.
- The attack settings were tuned on the first capture.
- The target is an unprotected build (no masking or shuffling).

## Use of AI tools

Claude Code (Anthropic) helped set up the mlkem-native implementation on the target,
write parts of the supporting code, and analyze the traces. All code and results were
reviewed and verified against the measured data by the author.
