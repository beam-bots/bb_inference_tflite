<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Guidance for coding agents working on `bb_inference_tflite`.

## What this package is

One `BB.Inference.Runtime`, `BB.Inference.TFLite`, over `tflite_elixir`. It loads an artefact,
describes it, and runs it, and prepares image inputs by delegating
`prepare_image/2` to `BB.Inference.Image.Nx`. `run/2` never quantises or
dequantises; an image input is quantised as it is prepared, and outputs are
dequantised by the model's codec. The contract and its reasons are in
`bb_inference`'s AGENTS.md.

## Design decisions worth not re-litigating

- **Raw types pass through.** `run/2` refuses an input whose type isn't the
  tensor's, rather than writing its bytes and letting the interpreter
  misread them.
- **Quantisation is reported per tensor or per axis**, from the tensor's
  `quantization_params`, as a `BB.Inference.Quantisation`.
- **The interpreter belongs to the model's process**, which serialises
  every call.
- **Images are prepared in Nx, not OpenCV.** `tflite_elixir` doesn't bring
  in evision, and James decided TFLite should use Nx, assuming users run a
  compiled Nx backend (EXLA etc.). On the binary backend it is seconds a
  frame; the moduledoc says so.

## Testing notes

The tests need no downloaded artefact. `test/support` writes a tiny model at
test time - by hand-encoding the format's bytes - into a `tmp_dir`, and the
tests load and run it.

## Running things

```bash
BB_VERSION=local mix check --no-retry
```

## Licensing headers

Every source file carries an SPDX header. A new file credits the user you're
working for, from `git config user.name`, with the current year.
