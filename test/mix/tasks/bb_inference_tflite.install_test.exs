# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule Mix.Tasks.BbInferenceTflite.InstallTest do
  use ExUnit.Case
  import Igniter.Test

  @moduletag :igniter

  test "installs bb_inference into the robot and shows a model using this runtime" do
    igniter =
      test_project()
      |> Igniter.compose_task("bb.install")
      |> apply_igniter!()
      |> Igniter.compose_task("bb_inference_tflite.install")

    assert_has_patch(igniter, "lib/test/robot.ex", """
    + |  use BB, extensions: [BB.Inference]
    """)

    assert Enum.any?(igniter.notices, &(&1 =~ "runtime BB.Inference.TFLite"))
  end
end
