# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.TFLiteTest do
  use ExUnit.Case, async: true

  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Image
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

  describe "prepare_image/2" do
    test "prepares a quantised image input in Nx" do
      quantisation = %Quantisation{scale: 1 / 128, zero_point: 128}

      tensor = %Tensor{
        name: "image",
        shape: {1, 8, 8, 3},
        type: {:u, 8},
        quantisation: quantisation
      }

      schema = Spark.Options.new!(Image.options_schema())
      opts = Spark.Options.validate!([mean: 127.5, std: 127.5], schema)

      {:ok, spec} = Image.spec(%Description{runtime: TFLite}, tensor, opts)

      # Luma 126 with neutral chroma is pixel 128 on every channel, which this
      # input's scale maps to 128 * 128 / 127.5, rounded to 129.
      grey = %{
        format: {:raw, :I420},
        width: 16,
        height: 16,
        data: :binary.copy(<<126>>, 256) <> :binary.copy(<<128>>, 128)
      }

      assert {:ok, prepared, _transform} = Image.prepare(grey, spec)
      assert Nx.shape(prepared) == {1, 8, 8, 3}
      assert Nx.type(prepared) == {:u, 8}
      assert prepared |> Nx.to_flat_list() |> Enum.uniq() == [129]
    end
  end
end
