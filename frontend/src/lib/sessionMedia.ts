/**
 * Keeps browser-local blob URLs for freshly uploaded videos/audio during the
 * current tab session so ResultPage can play them back even though the backend
 * deletes raw video/audio files after inference.
 */
const urlMap = new Map<string, string>();

export function storeSessionMediaUrl(analysisId: string, url: string): void {
  const prev = urlMap.get(analysisId);
  if (prev && prev !== url) {
    URL.revokeObjectURL(prev);
  }
  urlMap.set(analysisId, url);
}

export function getSessionMediaUrl(analysisId: string): string | null {
  return urlMap.get(analysisId) ?? null;
}
