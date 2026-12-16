import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(
  new URL('../../src/snippets/autoregressive/intern-s2-preview-deployment.jsx', import.meta.url),
  'utf8',
);
const hooksStart = source.indexOf('  const [values, setValues]');
const commandStart = source.indexOf('  const generateCommand =');
const commandEnd = source.indexOf('  const containerStyle =', commandStart);
assert.ok(hooksStart > 0 && commandStart > hooksStart && commandEnd > commandStart);
const setup = source.slice(0, hooksStart).replace(/^export /, '');
const build = new Function('selection', `${setup}
  const values = { ...getInitialState(), ...selection };
  ${source.slice(commandStart, commandEnd)}
  return generateCommand();
}; return InternS2PreviewDeployment();`);

const expected = ({ hardware, reasoning, toolcall, mtp = 'disabled' }) => {
  const flags = [
    '  --model-path internLM/Intern-S2-Preview',
    `  --tp ${hardware === 'xeon' ? 4 : 8}`,
  ];
  if (reasoning === 'enabled') flags.push('  --reasoning-parser qwen3');
  if (toolcall === 'enabled') flags.push('  --tool-call-parser qwen3_coder');
  if (hardware !== 'xeon' && mtp === 'enabled') {
    flags.push(
      '  --mamba-radix-cache-strategy extra_buffer',
      "  --speculative-algo 'NEXTN'",
      '  --speculative-eagle-topk 1',
      '  --speculative-num-steps 3',
      '  --speculative-num-draft-tokens 4',
    );
  }
  if (hardware === 'xeon') {
    flags.push(
      '  --device cpu',
      '  --disable-overlap-schedule',
      '  --trust-remote-code',
    );
  }
  flags.push('  --mem-fraction-static 0.8', '  --host 0.0.0.0', '  --port 30000');
  return `sglang serve \\\n${flags.join(' \\\n')}`;
};

for (const reasoning of ['disabled', 'enabled']) {
  for (const toolcall of ['disabled', 'enabled']) {
    const selection = { hardware: 'xeon', reasoning, toolcall, mtp: 'disabled' };
    test(`Xeon trusts remote code with reasoning=${reasoning}, toolcall=${toolcall}`, () => {
      assert.equal(build(selection), expected(selection));
    });

    for (const mtp of ['disabled', 'enabled']) {
      const selection = { hardware: 'h200', reasoning, toolcall, mtp };
      test(`H200 is unchanged with reasoning=${reasoning}, toolcall=${toolcall}, mtp=${mtp}`, () => {
        assert.equal(build(selection), expected(selection));
      });
    }
  }
}

test('a stale enabled MTP selection cannot add speculative flags to Xeon', () => {
  const selection = { hardware: 'xeon', reasoning: 'enabled', toolcall: 'enabled', mtp: 'enabled' };
  assert.equal(build(selection), expected(selection));
});

test('the default H200 command is unchanged', () => {
  assert.equal(build({}), expected({
    hardware: 'h200', reasoning: 'enabled', toolcall: 'enabled',
  }));
});
