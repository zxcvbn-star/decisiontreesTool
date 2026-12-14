(() => {
  const root = document.documentElement;
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));

  const setTab = (name, options = {}) => {
    root.dataset.tab = name;
    tabs.forEach((tab) => {
      const active = tab.dataset.tab === name;
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
      tab.tabIndex = active ? 0 : -1;
      if (active && options.focus) tab.focus();
    });
    if (options.updateUrl) {
      const target = name === 'opis' ? '#opis' : window.location.pathname + window.location.search;
      window.history.replaceState(null, '', target);
    }
    if (name === 'model') window.requestAnimationFrame(resizeCharts);
  };

  if (tabs.length) {
    setTab(root.dataset.tab === 'opis' ? 'opis' : 'model');
    tabs.forEach((tab, index) => {
      tab.addEventListener('click', () => setTab(tab.dataset.tab, { updateUrl: true }));
      tab.addEventListener('keydown', (event) => {
        const keys = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 };
        if (!(event.key in keys)) return;
        event.preventDefault();
        const next = tabs[(keys[event.key] + tabs.length) % tabs.length];
        setTab(next.dataset.tab, { focus: true, updateUrl: true });
      });
    });
    window.addEventListener('hashchange', () => setTab(window.location.hash === '#opis' ? 'opis' : 'model'));
  }

  const decimalsOf = (text) => {
    const dot = String(text).indexOf('.');
    return dot === -1 ? 0 : String(text).length - dot - 1;
  };

  const makeStepButton = (direction, label) => {
    const button = document.createElement('button');
    const arrow = document.createElement('span');
    button.type = 'button';
    button.className = 'step-btn step-' + direction;
    button.tabIndex = -1;
    button.setAttribute('aria-label', (direction === 'up' ? 'Zwiększ: ' : 'Zmniejsz: ') + label);
    arrow.className = 'step-arrow';
    arrow.setAttribute('aria-hidden', 'true');
    button.append(arrow);
    return button;
  };

  const controls = [];

  const enhance = (input) => {
    const min = Number(input.dataset.min);
    const max = Number(input.dataset.max);
    const stepText = input.dataset.step || '1';
    const step = Number(stepText);
    const decimals = decimalsOf(stepText);
    const labelElement = input.id ? document.querySelector('label[for="' + input.id + '"]') : null;
    const label = labelElement ? labelElement.textContent.trim() : input.name;

    const parse = () => {
      const text = input.value.trim();
      if (text === '') return null;
      const number = Number(text);
      return Number.isFinite(number) ? number : null;
    };
    const format = (number) => String(Number(number.toFixed(decimals)));
    const clamp = (number) => Math.min(max, Math.max(min, number));

    const wrapper = document.createElement('div');
    const row = document.createElement('div');
    const down = makeStepButton('down', label);
    const up = makeStepButton('up', label);
    wrapper.className = 'num-control';
    row.className = 'num-row';
    input.parentNode.insertBefore(wrapper, input);
    row.append(down, input, up);
    wrapper.append(row);

    let slider = null;
    if (input.dataset.slider === '1') {
      slider = document.createElement('input');
      slider.type = 'range';
      slider.className = 'num-slider';
      slider.min = String(min);
      slider.max = String(max);
      slider.step = stepText;
      slider.setAttribute('aria-label', 'Suwak: ' + label);
      if (input.getAttribute('aria-describedby')) slider.setAttribute('aria-describedby', input.getAttribute('aria-describedby'));
      wrapper.append(slider);
    }

    input.setAttribute('role', 'spinbutton');
    input.setAttribute('aria-valuemin', String(min));
    input.setAttribute('aria-valuemax', String(max));

    const refresh = () => {
      const value = parse();
      const valid = value !== null && value >= min && value <= max;
      if (valid) {
        input.setAttribute('aria-valuenow', String(value));
      } else {
        input.removeAttribute('aria-valuenow');
      }
      down.disabled = valid && value <= min;
      up.disabled = valid && value >= max;
      if (slider) slider.value = String(valid ? value : clamp(value === null ? min : value));
    };

    const commit = (number) => {
      input.value = format(clamp(number));
      input.dispatchEvent(new Event('input', { bubbles: true }));
      refresh();
    };

    const stepBy = (direction, multiplier = 1) => {
      let base = parse();
      if (base === null) {
        const initial = Number(input.defaultValue);
        base = Number.isFinite(initial) && input.defaultValue.trim() !== '' ? initial : min;
      }
      commit(base + direction * step * multiplier);
    };

    down.addEventListener('click', () => stepBy(-1));
    up.addEventListener('click', () => stepBy(1));
    input.addEventListener('input', refresh);
    input.addEventListener('keydown', (event) => {
      const moves = { ArrowUp: [1, 1], ArrowDown: [-1, 1], PageUp: [1, 10], PageDown: [-1, 10] };
      if (!(event.key in moves)) return;
      event.preventDefault();
      stepBy(moves[event.key][0], moves[event.key][1]);
    });
    if (slider) {
      slider.addEventListener('input', () => commit(Number(slider.value)));
    }
    controls.push(refresh);
    refresh();
  };

  document.querySelectorAll('input[data-min]').forEach(enhance);

  const refreshAll = () => controls.forEach((refresh) => refresh());
  document.querySelectorAll('form.params-form').forEach((form) => {
    form.addEventListener('reset', () => window.setTimeout(refreshAll, 0));
  });
  window.addEventListener('pageshow', refreshAll);
})();
