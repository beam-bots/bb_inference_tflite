# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Inference.TFLite.TinyTFLite do
  @moduledoc """
  Writes tiny TensorFlow Lite models, encoded by hand, so the tests need
  neither a downloaded artefact nor a Python toolchain.

  - `float/1`: one `f32` input `x` of shape `{1, 3}`, and two outputs in this
    order: `doubled` (`x + x`) and `squared` (`x * x`).
  - `quantised/1`: one `u8` input `x` of shape `{1, 3}` (scale 0.5, zero
    point 10) and one `u8` output `doubled` (scale 1.0, zero point 20).

  Field numbers are from TensorFlow Lite's `schema.fbs`. The flatbuffer is
  laid out front to back: every table is preceded by its vtable, and
  everything a table refers to comes after it.
  """

  @float32 0
  @uint8 3
  @add 0
  @mul 18

  @doc "Write the float model to `path`."
  @spec float(Path.t()) :: Path.t()
  def float(path) do
    tensors = [
      tensor("x", @float32, nil),
      tensor("doubled", @float32, nil),
      tensor("squared", @float32, nil)
    ]

    operators = [operator(0, [0, 0], [1]), operator(1, [0, 0], [2])]
    write(path, model([@add, @mul], tensors, operators, [0], [1, 2]))
  end

  @doc "Write the quantised model to `path`."
  @spec quantised(Path.t()) :: Path.t()
  def quantised(path) do
    tensors = [
      tensor("x", @uint8, {0.5, 10}),
      tensor("doubled", @uint8, {1.0, 20})
    ]

    write(path, model([@add], tensors, [operator(0, [0, 0], [1])], [0], [1]))
  end

  defp write(path, root) do
    File.write!(path, file(root, "TFL3"))
    path
  end

  defp model(opcodes, tensors, operators, inputs, outputs) do
    subgraph =
      {:table,
       [
         {0, :ref, {:vector, :ref, tensors}},
         {1, :ref, {:vector, :i32, inputs}},
         {2, :ref, {:vector, :i32, outputs}},
         {3, :ref, {:vector, :ref, operators}},
         {4, :ref, {:string, "main"}}
       ]}

    operator_codes =
      for code <- opcodes,
          do: {:table, [{0, :i8, code}, {2, :i32, 1}, {3, :i32, code}]}

    {:table,
     [
       {0, :u32, 3},
       {1, :ref, {:vector, :ref, operator_codes}},
       {2, :ref, {:vector, :ref, [subgraph]}},
       {3, :ref, {:string, "tiny"}},
       {4, :ref, {:vector, :ref, [{:table, []}]}}
     ]}
  end

  defp tensor(name, type, quantisation) do
    fields = [
      {0, :ref, {:vector, :i32, [1, 3]}},
      {1, :i8, type},
      {2, :u32, 0},
      {3, :ref, {:string, name}}
    ]

    case quantisation do
      nil ->
        {:table, fields}

      {scale, zero_point} ->
        params =
          {:table,
           [{2, :ref, {:vector, :f32, [scale]}}, {3, :ref, {:vector, :i64, [zero_point]}}]}

        {:table, fields ++ [{4, :ref, params}]}
    end
  end

  defp operator(opcode_index, inputs, outputs) do
    {:table,
     [
       {0, :u32, opcode_index},
       {1, :ref, {:vector, :i32, inputs}},
       {2, :ref, {:vector, :i32, outputs}}
     ]}
  end

  # The file starts with the root table's offset and the identifier, so the
  # root is emitted from byte 8.
  defp file(root, identifier) do
    {body, root_position, _end} = emit(root, 8)
    <<root_position::little-32>> <> identifier <> body
  end

  # Emits `node` starting at absolute position `position`. Returns the bytes
  # from `position` on, where the node itself starts (which is what an
  # offset to it points at), and where its bytes end.
  defp emit({:string, value}, position) do
    start = align(position, 4)
    bytes = <<byte_size(value)::little-32>> <> value <> <<0>>
    {pad(start - position) <> bytes, start, start + byte_size(bytes)}
  end

  defp emit({:vector, :ref, nodes}, position) do
    start = align(position, 4)
    slots_end = start + 4 + 4 * length(nodes)

    {children, positions, finish} = emit_all(nodes, slots_end)

    slots =
      positions
      |> Enum.with_index()
      |> Enum.map(fn {child, index} -> <<child - (start + 4 + 4 * index)::little-32>> end)

    {pad(start - position) <>
       <<length(nodes)::little-32>> <> IO.iodata_to_binary(slots) <> children, start, finish}
  end

  defp emit({:vector, type, values}, position) do
    size = scalar_size(type)
    start = vector_start(position, max(size, 4))

    bytes =
      <<length(values)::little-32>> <> IO.iodata_to_binary(Enum.map(values, &scalar(type, &1)))

    {pad(start - position) <> bytes, start, start + byte_size(bytes)}
  end

  defp emit({:table, fields}, position) do
    slots =
      if fields == [], do: 0, else: fields |> Enum.map(&elem(&1, 0)) |> Enum.max() |> Kernel.+(1)

    vtable_start = align(position, 2)
    vtable_size = 4 + 2 * slots
    table_start = align(vtable_start + vtable_size, 4)

    {placed, table_end} =
      Enum.map_reduce(fields, table_start + 4, fn {index, kind, value}, cursor ->
        size = if kind == :ref, do: 4, else: scalar_size(kind)
        at = align(cursor, size)
        {{index, kind, value, at}, at + size}
      end)

    {children, child_positions, finish} =
      placed
      |> Enum.filter(fn {_index, kind, _value, _at} -> kind == :ref end)
      |> Enum.map(fn {_index, :ref, node, _at} -> node end)
      |> emit_all(table_end)

    child_by_field =
      placed
      |> Enum.filter(fn {_index, kind, _value, _at} -> kind == :ref end)
      |> Enum.map(fn {index, _kind, _value, _at} -> index end)
      |> Enum.zip(child_positions)
      |> Map.new()

    vtable =
      for index <- 0..(slots - 1)//1,
          into: <<vtable_size::little-16, table_end - table_start::little-16>>,
          do: vtable_entry(placed, index, table_start)

    {table, _cursor} =
      Enum.reduce(
        placed,
        {<<table_start - vtable_start::little-signed-32>>, table_start + 4},
        &place_field(&1, &2, child_by_field)
      )

    {pad(vtable_start - position) <>
       vtable <>
       pad(table_start - (vtable_start + vtable_size)) <>
       table <> pad(table_end - (table_start + byte_size(table))) <> children, table_start,
     finish}
  end

  defp vtable_entry(placed, index, table_start) do
    case Enum.find(placed, fn {i, _kind, _value, _at} -> i == index end) do
      nil -> <<0::little-16>>
      {_i, _kind, _value, at} -> <<at - table_start::little-16>>
    end
  end

  defp place_field({index, kind, value, at}, {bytes, cursor}, child_by_field) do
    value_bytes = field_bytes(kind, value, at, Map.get(child_by_field, index))
    {bytes <> pad(at - cursor) <> value_bytes, at + byte_size(value_bytes)}
  end

  defp field_bytes(:ref, _node, at, child), do: <<child - at::little-32>>
  defp field_bytes(kind, value, _at, _child), do: scalar(kind, value)

  defp emit_all(nodes, position) do
    {bytes, positions, finish} =
      Enum.reduce(nodes, {[], [], position}, fn node, {bytes, positions, cursor} ->
        {node_bytes, node_position, node_end} = emit(node, cursor)
        {[bytes, node_bytes], [node_position | positions], node_end}
      end)

    {IO.iodata_to_binary(bytes), Enum.reverse(positions), finish}
  end

  defp vector_start(position, element_alignment) do
    start = align(position, 4)

    if rem(start + 4, element_alignment) == 0,
      do: start,
      else: vector_start(start + 4, element_alignment)
  end

  defp scalar_size(type) when type in [:i8, :u8], do: 1
  defp scalar_size(type) when type in [:i32, :u32, :f32], do: 4
  defp scalar_size(:i64), do: 8

  defp scalar(:i8, value), do: <<value::little-signed-8>>
  defp scalar(:u8, value), do: <<value::little-8>>
  defp scalar(:i32, value), do: <<value::little-signed-32>>
  defp scalar(:u32, value), do: <<value::little-32>>
  defp scalar(:f32, value), do: <<value::little-float-32>>
  defp scalar(:i64, value), do: <<value::little-signed-64>>

  defp align(position, alignment) do
    case rem(position, alignment) do
      0 -> position
      remainder -> position + alignment - remainder
    end
  end

  defp pad(0), do: <<>>
  defp pad(bytes), do: :binary.copy(<<0>>, bytes)
end
