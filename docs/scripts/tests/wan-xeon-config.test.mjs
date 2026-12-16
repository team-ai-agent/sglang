import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import test from "node:test";

for (const version of ["1", "2"]) {
  const source = readFileSync(new URL(`../../src/snippets/configs/Wan/wan2${version}.jsx`, import.meta.url), "utf8");
  const { config } = await import("data:text/javascript," + encodeURIComponent(source));
  const selection = (overrides = {}) => ({
    ...config.commandBuilder.defaultSelection,
    ...Object.fromEntries(config.overlayDims.map((dim) => [dim.id, dim.default])),
    ...overrides,
  });
  const body = (s) => JSON.parse(config.curl(s).match(/-d '([\s\S]+)'$/)[1]);

  test(`Wan2.${version} Xeon 14B requests explicitly bound the smoke-test workload`, () => {
    for (const variant of ["t2v-14b", "i2v-14b"]) {
      const s = selection({ hw: "xeon", variant });
      const payload = body(s);
      assert.equal(payload.size, "832x480");
      assert.equal(payload.num_frames, 17);
      assert.equal((payload.num_frames - 1) % 4, 0);
      assert.equal(payload.num_inference_steps, 20);
      assert.equal(payload.seed, 42);
      assert.equal(payload.seconds, undefined);
      assert.equal(payload.input_reference, variant === "i2v-14b" ? "{{INPUT_IMAGE}}" : undefined);
      assert.equal(payload.model, version === "1"
        ? `Wan-AI/Wan2.1-${variant === "t2v-14b" ? "T2V-14B" : "I2V-14B-720P"}-Diffusers`
        : `Wan-AI/Wan2.2-${variant === "t2v-14b" ? "T2V" : "I2V"}-A14B-Diffusers`);
      assert.equal(spawnSync("bash", ["-n"], { input: config.curl(s) }).status, 0);
      const result = config.commandBuilder.resolveDeployment(s);
      assert.deepEqual(result.builder.errors, []);
      assert.ok(result.flags.includes("--tp-size 4"));
      assert.ok(result.flags.includes("--vae-config.use-parallel-decode false"));
      assert.deepEqual(result.env, ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu"]);
      assert.match(result.builder.warnings.join(" "), /smoke-test/);
      assert.match(result.builder.warnings.join(" "), /SGLANGT-2262/);
      assert.equal(result.verified, false);
    }
  });

  test(`Wan2.${version} retains GPU and smaller-model request defaults`, () => {
    for (const hw of config.supportedHardware) {
      for (const option of config.overlayDims.find((dim) => dim.id === "variant").options) {
        if (hw === "xeon" && option.id.endsWith("14b")) continue;
        const s = selection({ hw, variant: option.id });
        assert.deepEqual(body(s), {
          model: hw === "xeon"
            ? `Wan-AI/Wan2.${version}-${version === "1" ? "T2V-1.3B" : "TI2V-5B"}-Diffusers`
            : body(selection({ variant: option.id })).model,
          prompt: "A quiet street at dusk",
          ...(option.id.startsWith("i2v") ? { input_reference: "{{INPUT_IMAGE}}" } : {}),
        });
        assert.ok(!config.commandBuilder.resolveDeployment(s).flags.includes("--vae-config.use-parallel-decode false"));
      }
    }
  });
}
