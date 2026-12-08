import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const root = new URL('../../../', import.meta.url);
const read = path => readFileSync(new URL(path, root), 'utf8');

test('BMG VLA examples omit default flags and preserve correctly spaced platform wording', () => {
  for (const [page, models] of [
    ['FLUX/FLUX-3-Action', ['black-forest-labs/flux-3-action-droid']],
    ['OpenPI/Pi0.5', ['lerobot/pi05_base', 'lerobot/pi05_libero_base']],
  ]) {
    const source = read(`docs/cookbook/vla/${page}.mdx`);
    assert.ok(source.includes('GPUs (Battlemage, BMG)'));
    const bmg = source.slice(source.indexOf('on Intel Arc Pro B-Series GPUs (BMG):'));
    const commands = [...bmg.matchAll(/```bash Command\n([\s\S]*?)```/g)].slice(0, models.length);
    assert.deepEqual(commands.map(match => match[1].trim()), models.map(model => `sglang serve ${model}`));
  }
});

test('registered VLA model IDs route automatically and bind defaults remain loopback:30000', () => {
  const args = read('python/sglang/multimodal_gen/runtime/server_args/server_args.py');
  assert.match(args, /host: str \| None = "127.0.0.1"/);
  assert.match(args, /port: int \| None = 30000/);
  assert.match(args, /if self.warmup_mode is None:\n\s+self.warmup_mode = "off"/);
  assert.ok(read('python/sglang/multimodal_gen/configs/pipeline_configs/flux3_action.py').includes('"black-forest-labs/flux-3-action-droid"'));
  const pi = read('python/sglang/multimodal_gen/configs/pipeline_configs/pi05.py');
  for (const model of ['lerobot/pi05_base', 'lerobot/pi05_libero_base']) assert.ok(pi.includes(`"${model}"`));
  assert.match(read('python/sglang/cli/utils.py'), /if _is_diffusion_model_from_registry\(model_path\):/);
});
