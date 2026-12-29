(() => {
  const box = document.querySelector('[data-fits]');
  if (!box) return;
  const rows = JSON.parse(box.dataset.fits);
  const minError = Math.min(...rows.map(row => row.model_mae));
  const input = box.querySelector('input');
  const output = box.querySelector('output');
  function update() {
    const margin = Number(input.value);
    const [row] = rows.filter(row => row.model_mae <= minError + margin)
      .sort((a, b) => a.sql_bytes - b.sql_bytes || a.model_mae - b.model_mae);
    output.textContent = `Within ${margin} g of the lowest error, the smallest query uses ` +
      `${row.trees} trees at depth ${row.max_depth} and rate ${row.learning_rate}. ` +
      `It misses by ${row.model_mae.toFixed(1)} g on average and takes ${row.sql_bytes.toLocaleString('en-US')} bytes.`;
  }
  input.addEventListener('input', update);
  update();
  box.hidden = false;
})();
