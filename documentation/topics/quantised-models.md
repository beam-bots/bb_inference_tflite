<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Quantised models

Many TensorFlow Lite models are quantised: their tensors hold small integers,
usually `u8` or `s8`, standing in for real values. `BB.Inference.TFLite`
neither quantises a model's inputs nor dequantises its outputs. It reports
how the model's integers map to real values and passes the integers
through. The model's codec does the conversion. This page explains what
the runtime reports, what it accepts, and why the work sits in the codec.

## What `describe/1` reports

Each input and output tensor is described with its raw element type, such as
`{:u, 8}` or `{:s, 8}`, and, when it is quantised, a
`BB.Inference.Quantisation`. That struct holds the mapping
`real = (raw - zero_point) * scale` in one of two forms:

- **Per tensor**, with one `scale` and one `zero_point`, and `axis` `nil`.
- **Per axis**, with a list of scales and a list of zero points, one for each
  index along `axis`. Models with a scale for each channel use this form.

The values come from the tensor's own quantisation parameters, so they are
exactly what the converter wrote into the file. A tensor that isn't
quantised has `nil` quantisation.

Layout is always `nil`. TFLite tensors don't record one; NHWC is a
convention, and a codec infers it from the shape.

## What `run/2` accepts

`run/2` takes each input as a tensor of exactly the type `describe/1`
reported, and returns each output in its own type. An input of any other type
is refused with `{:wrong_type, name, expected: type, got: type}`. The runtime
doesn't cast it, and it doesn't write the tensor's bytes into the
interpreter. Writing an `f32` tensor's bytes into a `u8` input would make
the interpreter read each float as four unrelated pixels. Casting it would
truncate values the model expected in a different range. Either way the model
would run and return wrong answers without an error.

## Why the codec converts

An image codec can combine input quantisation with image preparation, and
dequantise only the output values it reads.

Converting a whole tensor element by element in Nx's binary backend costs
hundreds of milliseconds for a camera frame, which is longer than many models
take to run. An image codec doesn't need that step at all. It is already
scaling pixels while the image is an OpenCV matrix, to apply the model's
mean and standard deviation, and quantising an input is one more scale and
offset. Folded together, they are a single affine step per channel that
OpenCV applies while it converts the element type.

Outputs are similar. A detector's output often has thousands of rows, and
most are discarded after reading one value. A codec that dequantises only the
values it reads, with `BB.Inference.Quantisation.value/5`, never converts
the rest.

A runtime can't make either saving, because it doesn't know what the tensors
mean. If it dequantised every output, every model would pay the full cost on
every inference.

## An example

TensorFlow's quantised SSD MobileNet takes a `u8` image input with a scale of
1/128 and a zero point of 128. It was trained on pixels scaled to -1..1, so
its codec is configured with `mean: 127.5, std: 127.5`:

```elixir
model :detector do
  runtime BB.Inference.TFLite
  source "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
  archive_member "detect.tflite"
  sha256 "e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13"
  codec {BB.Estimator.ObjectDetection.FinalDetections, mean: 127.5, std: 127.5}
end
```

The codec normalises each pixel to `(pixel - 127.5) / 127.5`, then quantises
it to `real * 128 + 128`. Together these map almost exactly back onto the
raw pixel, which is what this model's input expects. The same options suit
the float version of the model, because they describe what the network was
trained on rather than how the file stores it.

The model's four outputs are quantised too, and `FinalDetections`
dequantises their values as it reads them. They are small, so it reads them
all. YOLOX's single output is much larger, so `BB.Estimator.Yolo.YoloX`
reads each row's objectness first and skips the rest of a row that fails.
