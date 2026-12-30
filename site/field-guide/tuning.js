(() => {
  const box = document.querySelector('[data-fits]');
  if (!box) return;
  const rows = JSON.parse(box.dataset.fits);
  const minError = Math.min(...rows.map(row => row.mae));
  const input = box.querySelector('input');
  const output = box.querySelector('output');
  rows.sort((a, b) => a.sql_bytes - b.sql_bytes || a.mae - b.mae ||
    a.rounds - b.rounds || a.depth - b.depth || a.rate - b.rate);
  function update() {
    const margin = Number(input.value);
    const row = rows.find(row => row.mae <= minError + margin);
    input.setAttribute('aria-valuetext', `${margin} grams`);
    output.textContent = `Within ${margin} g of the lowest error, the smallest query uses ` +
      `${row.rounds} trees at depth ${row.depth} and rate ${row.rate}. ` +
      `It misses by ${row.mae.toFixed(1)} g on average and takes ${row.sql_bytes.toLocaleString('en-US')} bytes.`;
  }
  input.addEventListener('input', update);
  update();
  box.hidden = false;
})();
