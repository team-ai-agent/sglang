import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import test from "node:test";

for (const version of ["1", "2"]) {
  const source = readFileSync(new URL(`../../src/snippets/configs/Wan/wan2${version}.jsx`, import.meta.url), "utf8");
  const { config } = await import("data:text/javascript," + encodeURIComponent(source));
  const models = version === "1" ? {
    "t2v-14b": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "i2v-14b": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
    "t2v-1_3b": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  } : {
    "t2v-14b": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "i2v-14b": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    "ti2v-5b": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
  };
  const selection = (overrides = {}) => {
    const base = {
      ...config.commandBuilder.defaultSelection,
      ...Object.fromEntries(config.overlayDims.map((dim) => [dim.id, dim.default])),
      ...overrides,
    };
    const gpuLimit = config.commandBuilder.resource?.limits?.gpus_per_node;
    if (gpuLimit?.disabledWhen?.(base) && !("gpus_per_node" in overrides)) {
      base.gpus_per_node = gpuLimit.disabledValue;
    }
    return base;
  };
  const body = (s) => JSON.parse(config.curl(s).match(/-d '([\s\S]+)'$/)[1]);

  test(`Wan2.${version} Xeon 14B requests explicitly bound the smoke-test workload`, () => {
    for (const variant of ["t2v-14b", "i2v-14b"]) {
      const s = selection({ hw: "xeon", variant });
      const payload = body(s);
      assert.equal(payload.size, "384x224");
      assert.equal(payload.num_frames, 9);
      assert.equal((payload.num_frames - 1) % 4, 0);
      assert.equal(payload.num_inference_steps, 20);
      assert.equal(payload.seed, 42);
      assert.equal(payload.quality, "exact");
      assert.equal(payload.seconds, undefined);
      assert.equal(payload.input_reference, variant === "i2v-14b" ? "{{INPUT_IMAGE}}" : undefined);
      assert.equal(payload.model, models[variant]);
      assert.equal(spawnSync("bash", ["-n"], { input: config.curl(s) }).status, 0);
      const result = config.commandBuilder.resolveDeployment(s);
      assert.deepEqual(result.builder.errors, []);
      assert.ok(result.flags.includes("--tp-size 1"));
      assert.equal(result.builder.topology.tp_size, 1);
      assert.ok(result.flags.includes("--vae-config.use-parallel-decode false"));
      assert.ok(result.flags.includes("--warmup-resolutions " + payload.size));
      assert.ok(result.flags.includes("--warmup-num-frames " + payload.num_frames));
      assert.ok(result.flags.includes("--warmup-sampling-params '{\"quality\":\"exact\"}'"));
      assert.equal(spawnSync("bash", ["-n"], {
        input: result.env.join(" ") + " sglang serve " + result.flags.join(" "),
      }).status, 0);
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
          model: models[option.id],
          prompt: "A quiet street at dusk",
          ...(option.id.startsWith("i2v") ? { input_reference: "{{INPUT_IMAGE}}" } : {}),
        });
        const result = config.commandBuilder.resolveDeployment(s);
        assert.ok(!result.flags.includes("--vae-config.use-parallel-decode false"));
        assert.ok(!result.flags.includes("--warmup-resolutions 384x224"));
        assert.ok(!result.flags.includes("--warmup-num-frames 9"));
        assert.ok(!result.flags.includes("--warmup-sampling-params '{\"quality\":\"exact\"}'"));
        if (hw === "xeon") assert.ok(result.flags.includes("--tp-size 4"));
      }
    }
  });
}
