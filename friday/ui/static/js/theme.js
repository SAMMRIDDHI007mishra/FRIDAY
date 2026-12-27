// Runs before first paint so a saved theme never flashes.
(function () {
  let saved = null;
  try { saved = localStorage.getItem("friday-theme"); } catch { /* storage blocked */ }
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
})();
