export const Qwen3Deployment = () => {
  // Model configurations
  const modelConfigs = {
    '235b': {
      baseName: '235B-A22B',
      hasThinkingVariants: true,
      h100: { tp: 8, ep: 0, bf16: true, fp8: true },
      h200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b200: { tp: 8, ep: 0, bf16: true, fp8: true },
      b300: { tp: 8, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 4, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 4, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 4, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 6, ep: 0, bf16: true, fp8: true }
    },
    '30b': {
      baseName: '30B-A3B',
      hasThinkingVariants: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon:   { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b:  { tp: 4, fp8Tp: 2, ep: 0, bf16: true, fp8: true },
    },
    '32b': {
      baseName: '32B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon:   { tp: 6, ep: 0, bf16: true, fp8: true },
      arc_b:  { tp: 4, ep: 0, bf16: true, fp8: true }
    },
    '14b': {
      baseName: '14B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 4, fp8Tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '8b': {
      baseName: '8B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '4b': {
      baseName: '4B',
      hasThinkingVariants: true,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '1.7b': {
      baseName: '1.7B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    },
    '0.6b': {
      baseName: '0.6B',
      hasThinkingVariants: false,
      h100: { tp: 1, ep: 0, bf16: true, fp8: true },
      h200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b200: { tp: 1, ep: 0, bf16: true, fp8: true },
      b300: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi300x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi325x: { tp: 1, ep: 0, bf16: true, fp8: true },
      mi355x: { tp: 1, ep: 0, bf16: true, fp8: true },
      xeon: { tp: 3, ep: 0, bf16: true, fp8: true },
      arc_b: { tp: 1, ep: 0, bf16: true, fp8: true }
    }
  };

  // Base options
  const baseOptions = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: [
        { id: 'b200', label: 'B200', default: true },
        { id: 'b300', label: 'B300', default: false },
        { id: 'h100', label: 'H100', default: false },
        { id: 'h200', label: 'H200', default: false },
        { id: 'mi300x', label: 'MI300X', default: false },
        { id: 'mi325x', label: 'MI325X', default: false },
        { id: 'mi355x', label: 'MI355X', default: false },
        { id: 'xeon', label: 'XEON', default: false },
        { id: 'arc_b', label: 'BMG', default: false },
      ]
    },
    modelsize: {
      name: 'modelsize',
      title: 'Model Size',
      items: [
        { id: '235b', label: '235B', subtitle: 'MOE', default: true },
        { id: '30b', label: '30B', subtitle: 'MOE', default: false },
        { id: '32b', label: '32B', subtitle: 'Dense', default: false },
        { id: '14b', label: '14B', subtitle: 'Dense', default: false },
        { id: '8b', label: '8B', subtitle: 'Dense', default: false },
        { id: '4b', label: '4B', subtitle: 'Dense', default: false },
        { id: '1.7b', label: '1.7B', subtitle: 'Dense', default: false },
        { id: '0.6b', label: '0.6B', subtitle: 'Dense', default: false }
      ]
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      items: [
        { id: 'bf16', label: 'BF16', default: true },
        { id: 'fp8', label: 'FP8', default: false }
      ]
    },
    category: {
      name: 'category',
      title: 'Categories',
      items: [
        { id: 'base', label: 'Base', default: true },
        { id: 'instruct', label: 'Instruct', default: false },
        { id: 'thinking', label: 'Thinking', default: false }
      ]
    },
    reasoningParser: {
      name: 'reasoningParser',
      title: 'Reasoning Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: true },
        { id: 'enabled', label: 'Enabled', default: false }
      ]
    }
  };

  // Get dynamic options based on current values
  const getDisplayOptions = (values) => {
    const options = { ...baseOptions };
    const currentModelConfig = modelConfigs[values.modelsize];

    if (values.hardware === 'arc_b') {
      const arcBConfig = currentModelConfig && currentModelConfig.arc_b;
      options.quantization = {
        ...baseOptions.quantization,
        items: baseOptions.quantization.items.map(item => ({
          ...item,
          disabled: !arcBConfig || !arcBConfig[item.id]
        }))
      };

      options.modelsize = {
        ...baseOptions.modelsize,
        items: baseOptions.modelsize.items.map(item => ({
          ...item,
          disabled: !modelConfigs[item.id].arc_b
        }))
      };
    }

    // If model doesn't have thinking variants, disable non-base category options
    const allowArcBThinking = values.hardware === 'arc_b' && values.modelsize === '30b';
    const allowArcBInstruct = values.hardware === 'arc_b' && values.modelsize === '30b' && values.quantization === 'fp8';
    if (values.hardware === 'arc_b' || (currentModelConfig && !currentModelConfig.hasThinkingVariants)) {
      options.category = {
        ...baseOptions.category,
        items: baseOptions.category.items.map(item => ({
          ...item,
          disabled:
            item.id !== 'base' &&
            !(allowArcBThinking && item.id === 'thinking') &&
            !(allowArcBInstruct && item.id === 'instruct')
        }))
      };
    }

    // Only show reasoningParser when category is not 'instruct'
    if (values.category === 'instruct') {
      delete options.reasoningParser;
    }

    if (values.hardware === 'arc_b' &&
        ((values.quantization === 'fp8' && values.modelsize === '32b') ||
         (values.quantization === 'bf16' && values.modelsize === '14b'))) {
      for (const name of ['reasoningParser', 'toolcall']) {
        if (options[name]) {
          options[name] = {
            ...options[name],
            items: options[name].items.map(item => ({ ...item, disabled: item.id !== 'disabled' }))
          };
        }
      }
    }

    return options;
  };

  // Initialize state
  const getInitialState = () => {
    const initialState = {};
    Object.entries(baseOptions).forEach(([key, option]) => {
      const defaultItem = option.items.find(item => item.default);
      initialState[key] = defaultItem ? defaultItem.id : option.items[0].id;
    });
    return initialState;
  };

  const [values, setValues] = useState(getInitialState);
  const [isDark, setIsDark] = useState(false);

  // Detect dark mode
  useEffect(() => {
    const checkDarkMode = () => {
      const html = document.documentElement;
      const isDarkMode = html.classList.contains('dark') ||
                         html.getAttribute('data-theme') === 'dark' ||
                         html.style.colorScheme === 'dark';
      setIsDark(isDarkMode);
    };
    checkDarkMode();
    const observer = new MutationObserver(checkDarkMode);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-theme', 'style'] });
    return () => observer.disconnect();
  }, []);

  const handleRadioChange = (optionName, value) => {
    setValues(prev => {
      if (prev.hardware === 'arc_b') {
        if (optionName === 'modelsize' && !modelConfigs[value]?.arc_b) return prev;
        if (optionName === 'quantization' && !modelConfigs[prev.modelsize].arc_b[value]) return prev;
        if (((prev.quantization === 'fp8' && prev.modelsize === '32b') ||
             (prev.quantization === 'bf16' && prev.modelsize === '14b')) &&
            ((['reasoningParser', 'toolcall'].includes(optionName) && value !== 'disabled') ||
             (optionName === 'category' && value !== 'base'))) return prev;
      }
      const newValues = { ...prev, [optionName]: value };

      if (prev.hardware === 'arc_b' && optionName === 'quantization' && value === 'bf16' && prev.modelsize === '30b' && prev.category === 'instruct') {
        newValues.category = 'base';
      }
      if (prev.hardware === 'arc_b' && optionName === 'quantization' && value === 'fp8' && prev.modelsize !== '30b') {
        newValues.category = 'base';
        newValues.reasoningParser = 'disabled';
        newValues.toolcall = 'disabled';
      }
      if (optionName === 'hardware' && value === 'arc_b') {
        if (!modelConfigs[newValues.modelsize].arc_b) {
          newValues.modelsize = '32b';
        }
        const arcBConfig = modelConfigs[newValues.modelsize].arc_b;
        if (!arcBConfig[newValues.quantization]) {
          newValues.quantization = arcBConfig.bf16 ? 'bf16' : 'fp8';
        }
        newValues.category = 'base';
      }

      if (newValues.hardware === 'arc_b' && optionName === 'modelsize') {
        const arcBConfig = modelConfigs[value].arc_b;
        if (!arcBConfig[newValues.quantization]) {
          newValues.quantization = arcBConfig.bf16 ? 'bf16' : 'fp8';
        }
      }

      if (newValues.hardware === 'arc_b' && ['14b', '8b', '4b', '1.7b', '0.6b'].includes(newValues.modelsize)) {
        newValues.category = 'base';
      }

      // Auto-switch to 'base' category for models without thinking variants
      if (optionName === 'modelsize') {
        const modelConfig = modelConfigs[value];
        if (modelConfig && !modelConfig.hasThinkingVariants) {
          if (newValues.category !== 'base') {
            newValues.category = 'base';
          }
        }
      }

      // Reset reasoningParser when switching to 'instruct' category
      if (optionName === 'category' && value === 'instruct') {
        newValues.reasoningParser = 'disabled';
      }

      if (newValues.hardware === 'arc_b' &&
          ((newValues.modelsize === '14b' && newValues.quantization === 'bf16') ||
           (newValues.modelsize === '32b' && newValues.quantization === 'fp8'))) {
        newValues.reasoningParser = 'disabled';
        newValues.toolcall = 'disabled';
      }

      return newValues;
    });
  };

  // Generate command
  const generateCommand = () => {
    const { hardware, modelsize, quantization, category, reasoningParser, toolcall } = values;
    if (hardware === 'arc_b' && quantization === 'fp8' && !modelConfigs[modelsize]?.arc_b?.fp8) {
      return '# Select the validated BMG 32B FP8 configuration or a listed single-GPU FP8 model';
    }
    if (hardware === 'arc_b' && modelsize === '14b' && quantization === 'bf16') {
      if (quantization !== 'bf16' || category !== 'base' || reasoningParser !== 'disabled' || toolcall !== 'disabled') {
        return '# Select the validated BMG 14B BF16 configuration';
      }
      return 'sglang serve --model Qwen/Qwen3-14B \\\n  --device xpu --attention-backend intel_xpu --tp 4 --page-size 64 \\\n  --context-length 16384 --mem-fraction-static 0.8 --max-running-requests 4';
    }
    if (hardware === 'arc_b' && modelsize === '32b' && quantization === 'fp8') {
      if (modelsize !== '32b' || category !== 'base' || reasoningParser !== 'disabled' || toolcall !== 'disabled') {
        return '# Select the validated BMG 32B FP8 configuration';
      }
      return 'sglang serve --model Qwen/Qwen3-32B-FP8 \\\n  --device xpu --attention-backend intel_xpu --tp 4 --page-size 64 \\\n  --context-length 16384 --mem-fraction-static 0.8 --max-running-requests 4';
    }
    const effectiveQuantization = quantization;

    // Special error handling
    const commandKey = `${hardware}-${modelsize}-${effectiveQuantization}-${category}`;
    if (commandKey === 'h100-235b-bf16-instruct' || commandKey === 'h100-235b-bf16-thinking') {
      return '# Error: Model is too large, cannot fit into 8*H100\n# Please use H200 (141GB) or select FP8 quantization';
    }

    const config = modelConfigs[modelsize];
    if (!config) {
      return `# Error: Unknown model size: ${modelsize}`;
    }

    const hwConfig = hardware === 'arc_b' && quantization === 'fp8' && config[hardware]?.fp8Tp !== undefined
      ? { ...config[hardware], tp: config[hardware].fp8Tp }
      : config[hardware];
    if (!hwConfig) {
      return `# Error: Unknown hardware platform: ${hardware}`;
    }

    const quantSuffix = effectiveQuantization === 'fp8' ? '-FP8' : '';

    // Build model name based on model category
    let modelName;
    if (config.hasThinkingVariants) {
      if (category === 'base') {
        modelName = `Qwen/Qwen3-${config.baseName}${quantSuffix}`;
      } else {
        const thinkingSuffix = category === 'thinking' ? '-Thinking' : '-Instruct';
        const dateSuffix = '-2507';
        modelName = `Qwen/Qwen3-${config.baseName}${thinkingSuffix}${dateSuffix}${quantSuffix}`;
      }
    } else {
      modelName = `Qwen/Qwen3-${config.baseName}${quantSuffix}`;
    }

    let cmd = 'python -m sglang.launch_server \\\n';
    cmd += `  --model ${modelName}`;

    if (hardware === 'xeon') {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (hardware === 'arc_b') {
      cmd += ` \\\n  --device xpu`;
    }

    if (hwConfig.tp > 1) {
      cmd += ` \\\n  --tp ${hwConfig.tp}`;
    }

    let ep = hwConfig.ep;
    if (effectiveQuantization === 'fp8' && hwConfig.tp === 8) {
      ep = 2;
    }

    if (ep > 0) {
      cmd += ` \\\n  --ep ${ep}`;
    }

    // Add reasoning parser
    if (reasoningParser === 'enabled' && category !== 'instruct') {
      cmd += ' \\\n  --reasoning-parser qwen3';
    }

    // Add tool call parser
    if (toolcall === 'enabled') {
      cmd += ' \\\n  --tool-call-parser qwen';
    }

    if (hardware === 'b300') {
      cmd += ' \\\n  --enforce-disable-flashinfer-allreduce-fusion';
    }

    if (hardware === 'arc_b') {
      cmd += ' \\\n  --attention-backend intel_xpu \\\n  --page-size 64';
      cmd += ' \\\n  --cuda-graph-backend-decode full \\\n  --cuda-graph-backend-prefill breakable';
    }

    return cmd;
  };

  // Get current display options
  const displayOptions = getDisplayOptions(values);

  // Styles - with dark mode support
  const containerStyle = { maxWidth: '900px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '4px' };
  const cardStyle = { padding: '8px 12px', border: `1px solid ${isDark ? '#374151' : '#e5e7eb'}`, borderLeft: `3px solid ${isDark ? '#E85D4D' : '#D45D44'}`, borderRadius: '4px', display: 'flex', alignItems: 'center', gap: '12px', background: isDark ? '#1f2937' : '#fff' };
  const titleStyle = { fontSize: '13px', fontWeight: '600', minWidth: '140px', flexShrink: 0, color: isDark ? '#e5e7eb' : 'inherit' };
  const itemsStyle = { display: 'flex', rowGap: '2px', columnGap: '6px', flexWrap: 'wrap', alignItems: 'center', flex: 1 };
  const labelBaseStyle = { padding: '4px 10px', border: `1px solid ${isDark ? '#9ca3af' : '#d1d5db'}`, borderRadius: '3px', cursor: 'pointer', display: 'inline-flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontWeight: '500', fontSize: '13px', transition: 'all 0.2s', userSelect: 'none', minWidth: '45px', textAlign: 'center', flex: 1, background: isDark ? '#374151' : '#fff', color: isDark ? '#e5e7eb' : 'inherit' };
  const checkedStyle = { background: '#D45D44', color: 'white', borderColor: '#D45D44' };
  const disabledStyle = { cursor: 'not-allowed', opacity: 0.5 };
  const subtitleStyle = { display: 'block', fontSize: '9px', marginTop: '1px', lineHeight: '1.1', opacity: 0.7 };
  const commandDisplayStyle = { flex: 1, padding: '12px 16px', background: isDark ? '#111827' : '#f5f5f5', borderRadius: '6px', fontFamily: "'Menlo', 'Monaco', 'Courier New', monospace", fontSize: '12px', lineHeight: '1.5', color: isDark ? '#e5e7eb' : '#374151', whiteSpace: 'pre-wrap', overflowX: 'auto', margin: 0, border: `1px solid ${isDark ? '#374151' : '#e5e7eb'}` };

  return (
    <div style={containerStyle} className="not-prose">
      {Object.entries(displayOptions).map(([key, option]) => (
        <div key={key} style={cardStyle}>
          <div style={titleStyle}>{option.title}</div>
          <div style={itemsStyle}>
            {option.items.map(item => {
              const isChecked = values[option.name] === item.id;
              const isDisabled = item.disabled;
              return (
                <label key={item.id} style={{ ...labelBaseStyle, ...(isChecked ? checkedStyle : {}), ...(isDisabled ? disabledStyle : {}) }}>
                  <input type="radio" name={option.name} value={item.id} checked={isChecked} disabled={isDisabled} onChange={() => handleRadioChange(option.name, item.id)} style={{ display: 'none' }} />
                  {item.label}
                  {item.subtitle && <small style={{ ...subtitleStyle, color: isChecked ? 'rgba(255,255,255,0.85)' : 'inherit' }}>{item.subtitle}</small>}
                </label>
              );
            })}
          </div>
        </div>
      ))}
      <div style={cardStyle}>
        <div style={titleStyle}>Run this Command:</div>
        <pre style={commandDisplayStyle}>{generateCommand()}</pre>
      </div>
    </div>
  );
};
