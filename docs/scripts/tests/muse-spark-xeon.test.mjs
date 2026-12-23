import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const docs = new URL("../../", import.meta.url);
const configSource = readFileSync(
  new URL("src/snippets/configs/meta-models/muse-spark.jsx", docs),
  "utf8",
);
const { config } = await import("data:text/javascript," + encodeURIComponent(configSource));
const page = readFileSync(
  new URL("cookbook/autoregressive/Meta/MuseSparkOpen.mdx", docs),
  "utf8",
);
const engineSource = readFileSync(new URL("src/snippets/_deployment.jsx", docs), "utf8");
const start = engineSource.indexOf("  // ==== COMMAND ENGINE ====");
const end = engineSource.indexOf("  // ==== end COMMAND ENGINE ====");
assert.ok(start >= 0 && end > start, "Deployment command engine markers are missing");
const engine = new Function(
  "config",
  `${engineSource.slice(start, end)}\nreturn { renderCommand, findCell };`,
)(config);
const env = Object.fromEntries(
  Object.entries(config.placeholders).map(([key, spec]) => [key, spec.default]),
);

test("Muse Spark installation and Xeon deployment use the same release image", () => {
  const pull = page.match(/^docker pull (\S+)\s+# Intel Xeon CPU$/m);
  assert.ok(pull, "Intel Xeon installation command is missing");
  assert.match(config.dockerImages.xeon, /^lmsysorg\/sglang(?:-cpu)?:v\d+\.\d+\.\d+-xeon$/);
  assert.equal(pull[1], config.dockerImages.xeon);
  assert.doesNotMatch(page + configSource, /(?:dev-muse-spark|muse-spark-1\.2)-xeon/);
});

for (const strategy of ["low-latency", "high-throughput"]) {
  test(`Muse Spark Xeon ${strategy} preserves the CPU recipe in both run modes`, () => {
    const selection = { hw: "xeon", quant: "int4", strategy };
    const cell = engine.findCell(config.cells, selection);
    assert.ok(cell, "Xeon INT4 deployment cell is missing");
    const docker = engine.renderCommand(cell, selection, env, "docker");
    assert.ok(docker.includes(config.dockerImages.xeon));
    assert.match(docker, /--env SGLANG_USE_CPU_ENGINE=1\b/);
    assert.doesNotMatch(docker, /--gpus/);
    const command = engine.renderCommand(cell, selection, env, "python")
      .replace(/\\\n\s*/g, " ").replace(/\s+/g, " ").trim();
    assert.equal(
      command,
      "SGLANG_USE_CPU_ENGINE=1 sglang serve"
        + " --model-path intel-ai/Muse-Spark-Open-816B-A42B-INT4"
        + " --tp-size 6 --page-size 1 --host 0.0.0.0 --port 30000"
        + " --reasoning-parser muse --tool-call-parser muse",
    );
  });
}
