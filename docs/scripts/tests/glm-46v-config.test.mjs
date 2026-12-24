import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
const { config } = await import("data:text/javascript," + encodeURIComponent(
  read("src/snippets/configs/zai-org/glm-46v.jsx"),
));
const deployment = read("src/snippets/_deployment.jsx");
const start = deployment.indexOf("  const optionVisible =");
const end = deployment.indexOf("  const isCommentOnlyCommand =", start);
assert.ok(start >= 0 && end > start, "Could not locate shared selection normalization");
const { initialDynamicSelection, normalizeDynamicSelection } = new Function(
  "config",
  `const matchDimSpecs = config.matchDims;
   ${deployment.slice(start, end)}
   return { initialDynamicSelection, normalizeDynamicSelection };`,
)(config);
const quantization = config.matchDims.find((dim) => dim.id === "quantization");
const disabled = (option, selection) =>
  typeof option.disabled === "function" ? option.disabled(selection) : !!option.disabled;
const parsers = ["enabled", "disabled"];

for (const hw of config.supportedHardware) {
  const selection = (overrides = {}) => ({ ...config.defaultSelection, hw, ...overrides });

  test(`${hw}: Flash disables FP8 with an explanation, but keeps BF16 and full-size FP8`, () => {
    const flash = selection({ modelsize: "9b" });
    const fp8 = quantization.options.find((option) => option.id === "fp8");
    const bf16 = quantization.options.find((option) => option.id === "bf16");
    assert.equal(disabled(fp8, flash), true);
    assert.match(fp8.disableReason, /GLM-4\.6V-Flash.*BF16/);
    assert.equal(disabled(bf16, flash), false);
    assert.equal(disabled(fp8, selection({ modelsize: "106b" })), false);
  });

  test(`${hw}: direct invalid selections never emit a launch command for any parser combination`, () => {
    for (const reasoning of parsers) {
      for (const toolcall of parsers) {
        const command = config.resolveCommand(selection({
          modelsize: "9b", quantization: "fp8", reasoning, toolcall,
        }));
        assert.match(command, /^# Error:/);
        assert.match(command, /BF16/);
        assert.ok(command.split("\n").every((line) => line.startsWith("#")));
        assert.doesNotMatch(command, /--model|python -m|zai-org\/GLM-4\.6V-Flash-FP8/);
      }
    }
  });

  test(`${hw}: shared normalization snaps stale FP8 to BF16 without changing the Flash size`, () => {
    const fullFp8 = selection({ quantization: "fp8" });
    const flash = normalizeDynamicSelection(fullFp8, "modelsize", "9b");
    assert.equal(flash.modelsize, "9b");
    assert.equal(flash.quantization, "bf16");
    assert.equal(normalizeDynamicSelection(flash, "quantization", "fp8").quantization, "bf16");
    const stale = selection({ modelsize: "9b", quantization: "fp8" });
    assert.equal(normalizeDynamicSelection(stale).quantization, "bf16");
    const full = normalizeDynamicSelection(flash, "modelsize", "106b");
    assert.equal(normalizeDynamicSelection(full, "quantization", "fp8").quantization, "fp8");
    for (const target of config.supportedHardware) {
      const changed = normalizeDynamicSelection(flash, "hw", target);
      assert.equal(changed.hw, target);
      assert.equal(changed.modelsize, "9b");
      assert.equal(changed.quantization, "bf16");
    }
  });

  test(`${hw}: all valid checkpoints retain their exact hardware and parser flags`, () => {
    for (const [modelsize, precision, model] of [
      ["9b", "bf16", "zai-org/GLM-4.6V-Flash"],
      ["106b", "bf16", "zai-org/GLM-4.6V"],
      ["106b", "fp8", "zai-org/GLM-4.6V-FP8"],
    ]) {
      for (const reasoning of parsers) {
        for (const toolcall of parsers) {
          const command = config.resolveCommand(selection({
            modelsize, quantization: precision, reasoning, toolcall,
          }));
          const expected = ["python", "-m", "sglang.launch_server", "--model", model];
          if (hw === "xeon") expected.push("--device", "cpu", "--disable-overlap-schedule");
          if (modelsize === "106b") {
            expected.push("--tp", hw === "xeon" ? "4" : "8");
            if (hw !== "xeon") expected.push("--mm-enable-dp-encoder");
          } else if (hw === "xeon") {
            expected.push("--tp", "2");
          }
          if (reasoning === "enabled") expected.push("--reasoning-parser", "glm45");
          if (toolcall === "enabled") expected.push("--tool-call-parser", "glm");
          if (hw === "b300") {
            expected.push("--attention-backend", "flashinfer",
              "--enforce-disable-flashinfer-allreduce-fusion", "--cuda-graph-backend-decode", "disabled");
          }
          assert.deepEqual(command.replace(/\\\n/g, " ").trim().split(/\s+/), expected);
        }
      }
    }
  });
}

test("the default selection and cookbook entry point remain valid", () => {
  assert.deepEqual(initialDynamicSelection(), config.defaultSelection);
  const page = read("cookbook/autoregressive/GLM/GLM-4.6V.mdx");
  assert.match(page, /import \{ config \} from "\/src\/snippets\/configs\/zai-org\/glm-46v\.jsx"/);
  assert.match(page, /<Deployment config=\{config\} \/>/);
});
