// Exercise the selector's real command builder without React or a JSX dependency.
// Usage: node --test docs/scripts/tests/intern-s1-deployment.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../src/snippets/autoregressive/intern-s1-deployment.jsx', import.meta.url), 'utf8');
const setupStart = source.indexOf('{') + 1;
const hooksStart = source.indexOf('  const [values, setValues]');
const commandStart = source.indexOf('  const generateCommand =');
const commandEnd = source.indexOf('  const containerStyle =', commandStart);
assert.ok(setupStart > 0 && hooksStart > setupStart && commandStart > hooksStart && commandEnd > commandStart,
  'The component must retain its setup and command-builder boundaries');
const build = new Function('selection', `
  ${source.slice(setupStart, hooksStart)}
  const values = { ...getInitialState(), ...selection };
  ${source.slice(commandStart, commandEnd)}
  return generateCommand();
`);

const expectedCommand = ({ hardware, modelsize, quantization, reasoning, toolcall }) => {
  const model = `internlm/Intern-${modelsize}`;
  const flags = [`  --model ${model}${quantization === 'fp8' ? '-FP8' : ''}`];
  if (hardware === 'xeon') flags.push('  --device cpu', '  --disable-overlap-schedule');
  if (modelsize === 'S1') {
    flags.push(`  --tp ${hardware === 'xeon' ? 4 : 8}`);
    if (hardware !== 'xeon' && quantization === 'fp8') flags.push('  --ep 2');
  }
  if (quantization === 'fp8') flags.push(`  --tokenizer-path ${model}`);
  if (reasoning === 'enabled') flags.push('  --reasoning-parser interns1');
  if (toolcall === 'enabled') flags.push('  --tool-call-parser interns1');
  flags.push('  --trust-remote-code');
  if (hardware === 'b300') flags.push('  --attention-backend flashinfer');
  return `python -m sglang.launch_server \\\n${flags.join(' \\\n')}`;
};

for (const hardware of ['xeon', 'h100', 'h200', 'b200', 'b300']) {
  for (const modelsize of ['S1', 'S1-mini']) {
    for (const quantization of ['bf16', 'fp8']) {
      for (const reasoning of ['disabled', 'enabled']) {
        for (const toolcall of ['disabled', 'enabled']) {
          const selection = { hardware, modelsize, quantization, reasoning, toolcall };
          test(`${hardware} ${modelsize} ${quantization} reasoning=${reasoning} toolcall=${toolcall}`, () => {
            const command = build(selection);
            assert.equal(command, expectedCommand(selection));
            if (hardware === 'xeon' && modelsize === 'S1') {
              const tp = Number(command.match(/--tp (\d+)/)[1]);
              for (const dimension of [3200, 12800, 4096, 64, 4, 1536]) {
                assert.equal(dimension % tp, 0, `${dimension} must divide evenly across TP=${tp}`);
              }
            }
          });
        }
      }
    }
  }
}

test('the default NVIDIA command is unchanged', () => {
  assert.equal(build({}), expectedCommand({
    hardware: 'b200', modelsize: 'S1', quantization: 'bf16', reasoning: 'disabled', toolcall: 'disabled',
  }));
});

test('invalid hardware and quantization do not emit a launch command', () => {
  for (const selection of [{ hardware: 'invalid' }, { quantization: 'invalid' }]) {
    assert.equal(build(selection), '# Please select a valid hardware and quantization combination');
  }
});
