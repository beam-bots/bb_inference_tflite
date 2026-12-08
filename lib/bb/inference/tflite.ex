# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.TFLite do
  @moduledoc """
  A `BB.Inference.Runtime` that runs `.tflite` models through
  `tflite_elixir`.

      model :detector do
        runtime BB.Inference.TFLite
        source "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
        archive_member "detect.tflite"
        sha256 "e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13"
        codec {BB.Estimator.ObjectDetection.FinalDetections, mean: 127.5, std: 127.5}
      end

  ## Quantised models

  Quantised tensors pass through as they are. `describe/1` reports each
  tensor's raw type - `{:u, 8}`, `{:s, 8}` - and its scale and zero point as a
  `BB.Inference.Quantisation`: per-tensor where the model has one scale, and
  per-axis, with the axis, where it has one per channel. `run/2` takes inputs
  already in that raw type and returns outputs in theirs. The codec
  quantises and dequantises, where it is cheap.

  ## What `describe/1` can't report

  - **layout** - always `nil`. TFLite tensors carry no layout; NHWC is a
    convention, and codecs infer it from the shape.

  ## Images

  `prepare_image/2` prepares image inputs in Nx, with
  `BB.Inference.Image.Nx`. It runs on the application's Nx compiler and
  backend; configure a compiled one, such as EXLA, because on Nx's default
  binary backend preparing a camera frame takes seconds:

      config :nx, default_backend: EXLA.Backend
      config :nx, :default_defn_options, compiler: EXLA

  ## The interpreter

  A TFLite interpreter belongs to one process. The model's controller is the
  only process that calls `run/2`, so calls are serialised there.

  ## Options

  - `:threads` - interpreter threads. Defaults to the number of online
    schedulers.
  """

  @behaviour BB.Inference.Runtime

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias TFLiteElixir.{FlatBufferModel, Interpreter, InterpreterBuilder, TFLiteTensor}
  alias TFLiteElixir.Ops.Builtin.BuiltinResolver

  @impl true
  def load(path, opts) do
    with {:ok, model} <- build_model(path),
         {:ok, resolver} <- BuiltinResolver.new(),
         {:ok, builder} <- InterpreterBuilder.new(model, resolver),
         :ok <- InterpreterBuilder.set_num_threads(builder, threads(opts)),
         {:ok, interpreter} <- Interpreter.new(),
         :ok <- build_interpreter(builder, interpreter),
         :ok <- Interpreter.allocate_tensors(interpreter),
         {:ok, input_ids} <- Interpreter.inputs(interpreter),
         {:ok, output_ids} <- Interpreter.outputs(interpreter) do
      inputs = Enum.map(input_ids, &Interpreter.tensor(interpreter, &1))
      outputs = Enum.map(output_ids, &Interpreter.tensor(interpreter, &1))

      {:ok,
       %{
         interpreter: interpreter,
         inputs: inputs,
         outputs: outputs,
         description: %Description{
           inputs: Enum.map(inputs, &describe_tensor/1),
           outputs: Enum.map(outputs, &describe_tensor/1)
         }
       }}
    else
      {:error, reason} -> {:error, {:tflite, reason}}
    end
  end

  @impl true
  def describe(%{description: description}), do: description

  @impl true
  def run(%{interpreter: interpreter, inputs: inputs, outputs: outputs}, values) do
    with :ok <- set_inputs(interpreter, inputs, values),
         :ok <- invoke(interpreter) do
      read_outputs(interpreter, outputs)
    end
  end

  @impl true
  def can?(:describe_names), do: true
  def can?(:describe_shapes), do: true
  def can?(:describe_types), do: true
  def can?(:describe_quantisation), do: true
  def can?({:format, :tflite}), do: true
  def can?(_capability), do: false

  @impl true
  defdelegate prepare_image(frame, spec), to: BB.Inference.Image.Nx, as: :prepare

  defp threads(opts), do: Keyword.get(opts, :threads, System.schedulers_online())

  defp build_model(path) do
    if File.regular?(path) do
      case FlatBufferModel.build_from_file(path) do
        %FlatBufferModel{} = model -> {:ok, model}
        {:error, reason} -> {:error, reason}
      end
    else
      {:error, {:no_such_file, path}}
    end
  end

  defp build_interpreter(builder, interpreter) do
    case InterpreterBuilder.build(builder, interpreter) do
      :ok -> :ok
      {:ok, :delegate_declined} -> :ok
      error -> error
    end
  end

  defp set_inputs(interpreter, inputs, values) do
    inputs
    |> Enum.with_index()
    |> Enum.reduce_while(:ok, fn {tensor, index}, :ok ->
      case set_input(interpreter, tensor, index, values) do
        :ok -> {:cont, :ok}
        error -> {:halt, error}
      end
    end)
  end

  defp set_input(interpreter, tensor, index, values) do
    case Map.fetch(values, tensor.name) do
      {:ok, value} ->
        if Nx.type(value) == tensor.type,
          do: wrap(Interpreter.input_tensor(interpreter, index, Nx.to_binary(value))),
          else: {:error, {:wrong_type, tensor.name, expected: tensor.type, got: Nx.type(value)}}

      :error ->
        {:error, {:missing_input, tensor.name}}
    end
  end

  defp invoke(interpreter), do: wrap(Interpreter.invoke(interpreter))

  defp read_outputs(interpreter, outputs) do
    outputs
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, %{}}, fn {tensor, index}, {:ok, acc} ->
      case Interpreter.output_tensor(interpreter, index) do
        {:ok, binary} ->
          value = binary |> Nx.from_binary(tensor.type) |> Nx.reshape(tensor.shape)
          {:cont, {:ok, Map.put(acc, tensor.name, value)}}

        {:error, reason} ->
          {:halt, {:error, {:tflite, reason}}}
      end
    end)
  end

  defp wrap(:ok), do: :ok
  defp wrap({:error, reason}), do: {:error, {:tflite, reason}}

  defp describe_tensor(%TFLiteTensor{} = tensor) do
    %Tensor{
      name: tensor.name,
      shape: tensor.shape,
      type: tensor.type,
      quantisation: quantisation(tensor.quantization_params)
    }
  end

  defp quantisation(%{scale: [], zero_point: []}), do: nil

  defp quantisation(%{scale: [scale], zero_point: [zero_point]}),
    do: %Quantisation{scale: scale, zero_point: zero_point}

  defp quantisation(%{scale: scales, zero_point: zero_points, quantized_dimension: axis}),
    do: %Quantisation{scale: scales, zero_point: zero_points, axis: axis}
end
