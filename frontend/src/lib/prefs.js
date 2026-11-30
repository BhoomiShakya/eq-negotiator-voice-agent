// Per-viewer conveniences only. Storage can be blocked (private windows), so every access is guarded.
export function loadPref(key, fallback) {
  try {
    const raw = localStorage.getItem(`eq:${key}`);
    return raw === null ? fallback : JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function savePref(key, value) {
  try {
    localStorage.setItem(`eq:${key}`, JSON.stringify(value));
  } catch {
    /* ignore */
  }
}
