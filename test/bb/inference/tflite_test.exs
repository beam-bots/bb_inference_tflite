# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.TFLiteTest do
  use ExUnit.Case, async: true

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Inference.TFLite
  alias BB.Inference.TFLite.TinyTFLite

  @moduletag :tmp_dir

  describe "a float model" do
    setup %{tmp_dir: tmp_dir} do
      {:ok, handle} =
        TFLite.load(TinyTFLite.float(Path.join(tmp_dir, "float.tflite")), threads: 1)

      %{handle: handle}
    end

    test "is described in the model's order, with no quantisation", %{handle: handle} do
      assert TFLite.describe(handle) == %Description{
               inputs: [%Tensor{name: "x", shape: {1, 3}, type: {:f, 32}}],
               outputs: [
                 %Tensor{name: "doubled", shape: {1, 3}, type: {:f, 32}},
                 %Tensor{name: "squared", shape: {1, 3}, type: {:f, 32}}
               ]
             }
    end

    test "runs, returning every output by name", %{handle: handle} do
      assert {:ok, %{"doubled" => doubled, "squared" => squared}} =
               TFLite.run(handle, %{"x" => Nx.tensor([[1.0, 2.0, 3.0]])})

      assert Nx.to_flat_list(doubled) == [2.0, 4.0, 6.0]
      assert Nx.to_flat_list(squared) == [1.0, 4.0, 9.0]
    end

    test "refuses an input of the wrong type rather than reinterpreting it", %{handle: handle} do
      assert {:error, {:wrong_type, "x", expected: {:f, 32}, got: {:s, 32}}} =
               TFLite.run(handle, %{"x" => Nx.tensor([[1, 2, 3]], type: :s32)})
    end

    test "refuses a missing input", %{handle: handle} do
      assert {:error, {:missing_input, "x"}} = TFLite.run(handle, %{})
    end
  end

  describe "a quantised model" do
    setup %{tmp_dir: tmp_dir} do
      {:ok, handle} =
        TFLite.load(TinyTFLite.quantised(Path.join(tmp_dir, "quantised.tflite")), [])

      %{handle: handle}
    end

    test "reports raw types with their scale and zero point", %{handle: handle} do
      assert %Description{
               inputs: [
                 %Tensor{
                   name: "x",
                   type: {:u, 8},
                   quantisation: %Quantisation{scale: 0.5, zero_point: 10, axis: nil}
                 }
               ],
               outputs: [
                 %Tensor{
                   name: "doubled",
                   type: {:u, 8},
                   quantisation: %Quantisation{scale: 1.0, zero_point: 20, axis: nil}
                 }
               ]
             } = TFLite.describe(handle)
    end

    test "takes and gives raw values, converting neither", %{handle: handle} do
      # Raw 12, 14, 30 are 1.0, 2.0 and 10.0; doubled, those are raw 22, 24, 40.
      assert {:ok, %{"doubled" => doubled}} =
               TFLite.run(handle, %{"x" => Nx.tensor([[12, 14, 30]], type: :u8)})

      assert Nx.type(doubled) == {:u, 8}
      assert Nx.to_flat_list(doubled) == [22, 24, 40]
    end
  end

  describe "load/2" do
    test "refuses a file that doesn't exist", %{tmp_dir: tmp_dir} do
      path = Path.join(tmp_dir, "absent.tflite")
      assert {:error, {:tflite, {:no_such_file, ^path}}} = TFLite.load(path, [])
    end

    test "refuses a file that isn't a model", %{tmp_dir: tmp_dir} do
      path = Path.join(tmp_dir, "garbage.tflite")
      File.write!(path, "not a model at all")
      assert {:error, {:tflite, _reason}} = TFLite.load(path, [])
    end
  end

  test "can?/1 says what describe/1 reports" do
    assert TFLite.can?(:describe_quantisation)
    assert TFLite.can?({:format, :tflite})
    refute TFLite.can?(:describe_layout)
    refute TFLite.can?({:format, :onnx})
    refute TFLite.can?(:unload)
  end
end
