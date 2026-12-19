/**
 * Shared document-status and timestamp formatting helpers.
 */

export function isDocumentReady(doc) {
  return Boolean(doc && (doc.status === 'completed' || doc.status === 'ready'));
}

export function isDocumentPending(doc) {
  return Boolean(doc && (doc.status === 'queued' || doc.status === 'processing'));
}

function parseTimestamp(timestamp) {
  if (!timestamp) return null;
  // Backend stores Unix timestamps in seconds; JavaScript Date expects milliseconds.
  const timestampMs = typeof timestamp === 'number' && timestamp < 1e12
    ? timestamp * 1000
    : timestamp;
  const date = new Date(timestampMs);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatShortDate(timestamp) {
  const date = parseTimestamp(timestamp);
  if (!date) return '';
  return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

export function formatTimeOfDay(timestamp) {
  const date = parseTimestamp(timestamp);
  if (!date) return '';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
