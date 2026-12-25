import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const source = readFileSync(new URL('../../src/snippets/configs/zai-org/glm-46v.jsx', import.meta.url), 'utf8');
const { config } = await import('data:text/javascript,' + encodeURIComponent(source));
const deployment = readFileSync(new URL('../../src/snippets/_deployment.jsx', import.meta.url), 'utf8');
const start = deployment.indexOf('  // An option is visible');
const end = deployment.indexOf('  const isCommentOnlyCommand', start);
assert.ok(start >= 0 && end > start, 'Could not locate dynamic selection helpers');
const { normalizeDynamicSelection } = new Function(
  'config',
  `const matchDimSpecs = config.matchDims;
${deployment.slice(start, end)}
return { normalizeDynamicSelection };`,
)(config);
const quantization = config.matchDims.find((dim) => dim.id === 'quantization');
const fp8 = quantization.options.find((item) => item.id === 'fp8');
const bf16 = quantization.options.find((item) => item.id === 'bf16');
const disabled = (item, sel) => typeof item.disabled === 'function' ? item.disabled(sel) : !!item.disabled;
const parserStates = ['enabled', 'disabled'];
const selection = (hw, modelsize, quantization, reasoning = 'enabled', toolcall = 'enabled') =>
  ({ ...config.defaultSelection, hw, modelsize, quantization, reasoning, toolcall });

test('Flash disables FP8 with an actionable reason on every hardware target', () => {
  for (const hw of config.supportedHardware) {
    const flash = selection(hw, '9b', 'bf16');
    assert.equal(disabled(fp8, flash), true, hw);
    assert.match(fp8.disableReason, /not published/i);
    assert.match(fp8.disableReason, /BF16/);
    assert.equal(disabled(bf16, flash), false, hw);
    assert.equal(disabled(fp8, selection(hw, '106b', 'fp8')), false, hw);
  }
});

test('direct invalid selections never emit a launch command, regardless of hardware or parsers', () => {
  for (const hw of config.supportedHardware) {
    for (const reasoning of parserStates) {
      for (const toolcall of parserStates) {
        const command = config.resolveCommand(selection(hw, '9b', 'fp8', reasoning, toolcall));
        assert.match(command, /^# Error:/, `${hw}/${reasoning}/${toolcall}`);
        assert.match(command, /BF16.*106B/);
        assert.ok(command.split('\n').every((line) => line.startsWith('#')));
        assert.doesNotMatch(command, /--model|sglang\.launch_server/);
      }
    }
  }
});

test('switching size or hardware cannot retain or restore Flash FP8', () => {
  for (const hw of config.supportedHardware) {
    const large = selection(hw, '106b', 'fp8');
    const flash = normalizeDynamicSelection(large, 'modelsize', '9b');
    assert.equal(flash.modelsize, '9b', hw);
    assert.equal(flash.quantization, 'bf16', hw);
    assert.equal(normalizeDynamicSelection(flash, 'quantization', 'fp8').quantization, 'bf16', hw);
    assert.equal(normalizeDynamicSelection(selection(hw, '9b', 'fp8')).quantization, 'bf16', hw);
    for (const nextHw of config.supportedHardware) {
      const switched = normalizeDynamicSelection(flash, 'hw', nextHw);
      assert.equal(switched.quantization, 'bf16', `${hw} -> ${nextHw}`);
      assert.match(config.resolveCommand(switched), /--model zai-org\/GLM-4\.6V-Flash(?:\s|$)/);
    }
    const restored = normalizeDynamicSelection(flash, 'modelsize', '106b');
    assert.equal(normalizeDynamicSelection(restored, 'quantization', 'fp8').quantization, 'fp8', hw);
  }
});

test('published checkpoints retain their hardware and parser flags', () => {
  for (const hw of config.supportedHardware) {
    for (const [modelsize, quant, model] of [
      ['9b', 'bf16', 'GLM-4.6V-Flash'],
      ['106b', 'bf16', 'GLM-4.6V'],
      ['106b', 'fp8', 'GLM-4.6V-FP8'],
    ]) {
      for (const reasoning of parserStates) {
        for (const toolcall of parserStates) {
          const command = config.resolveCommand(selection(hw, modelsize, quant, reasoning, toolcall));
          assert.equal(/--model (\S+)/.exec(command)?.[1], `zai-org/${model}`);
          assert.equal(command.includes('--reasoning-parser glm45'), reasoning === 'enabled');
          assert.equal(command.includes('--tool-call-parser glm'), toolcall === 'enabled');
          assert.equal(command.includes('--device cpu'), hw === 'xeon');
          assert.equal(command.includes('--disable-overlap-schedule'), hw === 'xeon');
          if (hw === 'xeon') {
            assert.match(command, modelsize === '9b' ? /--tp 2(?:\s|$)/ : /--tp 4(?:\s|$)/);
          } else if (modelsize === '106b') {
            assert.match(command, /--tp 8(?:\s|$)/);
            assert.match(command, /--mm-enable-dp-encoder/);
          } else {
            assert.doesNotMatch(command, /--tp|--mm-enable-dp-encoder/);
          }
          if (hw === 'b300') {
            assert.match(command, /--attention-backend flashinfer/);
            assert.match(command, /--enforce-disable-flashinfer-allreduce-fusion/);
            assert.match(command, /--cuda-graph-backend-decode disabled/);
          }
        }
      }
    }
  }
});
