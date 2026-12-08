import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../src/snippets/autoregressive/llama31-deployment.jsx', import.meta.url), 'utf8');
const setupEnd = source.indexOf('  const [values, setValues]');
const changeStart = source.indexOf('  const handleRadioChange');
const commandEnd = source.indexOf('  // Styles', changeStart);
const render = new Function('selection', `
  ${source.slice(0, setupEnd).replace(/^export /, '')}
  const values = { ...getInitialState(), ...selection };
  let updated;
  const setValues = updater => { updated = updater(values); };
  ${source.slice(changeStart, commandEnd)}
  return { generateCommand, getDisplayOptions,
    update: (name, value) => { handleRadioChange(name, value); return updated; } };
};
return Llama31Deployment();
`);

test('removed W8A8 selection cannot leak into commands on any hardware', () => {
  for (const hardware of ['xeon', 'arc_b', 'h100', 'mi300x']) {
    const selection = { hardware, modelsize: '8b', category: 'instruct', quantization: 'w8a8' };
    const command = render(selection).generateCommand();
    assert.match(command, /--model-path meta-llama\/Llama-3.1-8B-Instruct/);
    assert.doesNotMatch(command, /RedHatAI|amd\/|w8a8|--quantization/);
    assert.ok(!render(selection).getDisplayOptions(selection).quantization.items.some(item => item.id === 'w8a8'));
  }
});

test('Xeon BF16 command and TP stay consistent across sizes and categories', () => {
  for (const modelsize of ['8b', '70b', '405b']) {
    for (const category of ['base', 'instruct']) {
      const state = { hardware: 'xeon', modelsize, category, quantization: 'fp8', optimization: 'latency' };
      const command = render(state).generateCommand();
      assert.match(command, new RegExp(`meta-llama/Llama-3.1-${modelsize.toUpperCase()}${category === 'instruct' ? '-Instruct' : ''}`));
      assert.ok(command.includes(`--tp ${modelsize === '8b' ? 3 : 6}`));
      assert.doesNotMatch(command, /amd\/|--quantization|--speculative/);
      assert.equal(render(state).update('category', category).quantization, 'bf16');
    }
  }
});

test('hardware switching is reversible and preserves existing GPU FP8 recipes', () => {
  const start = { hardware: 'h100', modelsize: '70b', category: 'instruct', quantization: 'fp8', optimization: 'basic' };
  const cpu = render(start).update('hardware', 'xeon');
  assert.equal(cpu.modelsize, '70b');
  assert.equal(cpu.quantization, 'bf16');
  const back = render(cpu).update('hardware', 'h100');
  const fp8 = render(back).update('quantization', 'fp8');
  assert.equal(render(fp8).generateCommand(), render(start).generateCommand());
  const amd = render({ ...start, hardware: 'mi300x' }).generateCommand();
  assert.match(amd, /amd\/Llama-3.1-70B-Instruct-FP8-KV/);
});
