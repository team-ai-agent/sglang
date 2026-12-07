import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../src/snippets/autoregressive/qwen3-vl-deployment.jsx', import.meta.url), 'utf8');
const setupEnd = source.indexOf('  const [values, setValues]');
const changeStart = source.indexOf('  const bmgSelection');
const commandEnd = source.indexOf('  // Styles', changeStart);
const render = new Function('selection', `
  ${source.slice(0, setupEnd).replace(/^export /, '')}
  const values = { ...getInitialState(), ...selection };
  let updated;
  const setValues = (updater) => { updated = updater(values); };
  ${source.slice(changeStart, commandEnd)}
  return { generateCommand, getDisplayOptions,
    update: (name, value) => { handleRadioChange(name, value); return updated; } };
};
return Qwen3VLDeployment();
`);

test('BMG 32B FP8 keeps its bounded command and supports switching to current-base models', () => {
  const state = render({}).update('hardware', 'arc_b');
  assert.equal(state.modelsize, '32b');
  assert.equal(state.quantization, 'fp8');
  assert.equal(state.toolcall, 'disabled');
  assert.ok(render(state).generateCommand().includes('--tp 4'));
  for (const modelsize of ['8b', '4b', '2b']) {
    const next = render(state).update('modelsize', modelsize);
    assert.equal(next.modelsize, modelsize);
    const command = render(next).generateCommand();
    assert.ok(command.includes(`Qwen/Qwen3-VL-${modelsize.toUpperCase()}`));
    assert.ok(!command.includes('--tp 4'));
    assert.ok(!command.startsWith('#'));
    const back = render(next).update('modelsize', '32b');
    assert.equal(back.quantization, 'fp8');
    assert.equal(back.thinking, 'instruct');
    assert.equal(back.toolcall, 'disabled');
    assert.equal(render(back).generateCommand(), render(state).generateCommand());
  }
  assert.deepEqual(render(state).update('quantization', 'bf16'), state);
  assert.deepEqual(render(state).update('toolcall', 'enabled'), state);
});
