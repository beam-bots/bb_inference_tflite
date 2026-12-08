<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

<img src="https://github.com/beam-bots/bb/blob/main/logos/beam_bots_logo.png?raw=true" alt="Beam Bots Logo" width="250" />

# bb_inference_tflite

[![CI](https://github.com/beam-bots/bb_inference_tflite/actions/workflows/ci.yml/badge.svg)](https://github.com/beam-bots/bb_inference_tflite/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Hex version badge](https://img.shields.io/hexpm/v/bb_inference_tflite.svg)](https://hex.pm/packages/bb_inference_tflite)
[![Hexdocs badge](https://img.shields.io/badge/docs-hexdocs-purple)](https://hexdocs.pm/bb_inference_tflite)
[![REUSE status](https://api.reuse.software/badge/github.com/beam-bots/bb_inference_tflite)](https://api.reuse.software/info/github.com/beam-bots/bb_inference_tflite)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/beam-bots/bb_inference_tflite)

A [`bb_inference`](https://github.com/beam-bots/bb_inference) runtime that
runs TensorFlow Lite models through
[tflite_elixir](https://hex.pm/packages/tflite_elixir).

```elixir
inference do
  model :detector do
    runtime BB.Inference.TFLite
    source "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
    archive_member "detect.tflite"
    sha256 "e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13"
    codec {BB.Estimator.ObjectDetection.FinalDetections, mean: 127.5, std: 127.5}
  end
end
```

## Quantised models

Raw values pass straight through: `describe/1` reports each tensor's raw
type with its scale and zero point, and `run/2` takes and returns tensors of
exactly those types. Image inputs are quantised as they are prepared, and
the model's codec dequantises outputs.
[Quantised models](documentation/topics/quantised-models.md) explains how,
and why.

## Images

Image inputs are prepared in Nx, with `BB.Inference.Image.Nx`. Configure a
compiled Nx backend, such as EXLA: on Nx's default binary backend, preparing
a camera frame takes seconds.

Layout is always `nil`: TFLite tensors carry none.

## Options

- `:threads` - interpreter threads; defaults to the number of online
  schedulers

## Installation

With [Igniter](https://hex.pm/packages/igniter):

```bash
mix igniter.install bb_inference_tflite
```

This adds the dependency and runs `bb_inference`'s installer, which adds
`BB.Inference` to the robot's extensions, adds the `:bb_inference` compiler
so builds fetch model artefacts, and ignores `priv/bb_inference/` in
`.gitignore`. Pass `--robot MyApp.Robot` to choose the robot. It then prints
a model declaration using this runtime to paste into the robot.

Or add it to your dependencies by hand:

```elixir
def deps do
  [
    {:bb_inference_tflite, "~> 0.1.0"}
  ]
end
```

## Documentation

- [Quantised models](https://hexdocs.pm/bb_inference_tflite/quantised-models.html) -
  what `describe/1` reports for a quantised tensor, what `run/2` accepts,
  and why the codec does the conversion
- [`bb_inference`](https://hexdocs.pm/bb_inference) - declaring models,
  codecs and runtimes
