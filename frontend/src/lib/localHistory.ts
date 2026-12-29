import type { AnalysisResponse, HistoryItemSummary, HistoryStats } from "../types/api";

const DB_NAME = "verilens_browser_history_v1";
const STORE = "analyses";

export interface StoredAnalysisRecord {
  analysis: AnalysisResponse;
  pdfUrl?: string | null;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE, { keyPath: "analysis.id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
  });
}

export async function saveLocalAnalysis(
  analysis: AnalysisResponse,
  pdfUrl?: string | null
): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put({ analysis, pdfUrl: pdfUrl ?? null } satisfies StoredAnalysisRecord);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error("Failed saving analysis locally"));
  });
}

export async function getAllLocalRecords(): Promise<StoredAnalysisRecord[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = () => resolve((req.result as StoredAnalysisRecord[]) ?? []);
    req.onerror = () => reject(req.error ?? new Error("Failed reading local history"));
  });
}

export async function getLocalRecord(id: string): Promise<StoredAnalysisRecord | null> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).get(id);
    req.onsuccess = () => resolve((req.result as StoredAnalysisRecord | undefined) ?? null);
    req.onerror = () => reject(req.error ?? new Error("Failed loading local record"));
  });
}

export async function deleteLocalRecord(id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error("Failed deleting local record"));
  });
}

export function toHistorySummary(a: AnalysisResponse): HistoryItemSummary {
  return {
    id: a.id,
    created_at: a.created_at,
    filename: a.filename,
    media_type: a.media_type,
    file_size_bytes: a.file_size_bytes,
    sha256_hash: a.sha256_hash,
    verdict: a.verdict,
    risk_level: a.risk_level,
    fake_probability: a.fake_probability,
    authenticity_score: a.authenticity_score,
    confidence: a.confidence,
    agreement_score: a.agreement_score,
    processing_ms: a.processing_ms,
    is_starred: a.is_starred,
    thumbnail_url: a.thumbnail_url,
    summary: a.summary,
  };
}

export function computeLocalStats(records: StoredAnalysisRecord[]): HistoryStats {
  const by_verdict: Record<string, number> = {};
  const by_media_type: Record<string, number> = {};
  let sumFake = 0;
  let sumMs = 0;
  let flagged = 0;
  let starred = 0;

  for (const { analysis: a } of records) {
    by_verdict[a.verdict] = (by_verdict[a.verdict] ?? 0) + 1;
    by_media_type[a.media_type] = (by_media_type[a.media_type] ?? 0) + 1;
    sumFake += a.fake_probability;
    sumMs += a.processing_ms;
    if (a.verdict === "Suspicious" || a.verdict === "Likely Manipulated") flagged++;
    if (a.is_starred) starred++;
  }
  const n = records.length;
  return {
    total_scans: n,
    by_verdict,
    by_media_type,
    avg_fake_probability: n > 0 ? sumFake / n : 0,
    avg_processing_ms: n > 0 ? sumMs / n : 0,
    flagged_count: flagged,
    starred_count: starred,
  };
}
