// Keeps the last separated track in IndexedDB so a page reload can reopen
// the mixer instead of dropping back to the upload screen.
const DB_NAME = "riffapart";
const STORE = "session";
const KEY = "last";

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function run(mode, fn) {
  const db = await openDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = fn(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req?.result);
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

// blobs: { [stemId]: Blob }
export const saveSession = (fileName, blobs) =>
  run("readwrite", (s) => s.put({ fileName, blobs }, KEY)).catch(() => {});

export const loadSession = () =>
  run("readonly", (s) => s.get(KEY)).catch(() => null);

export const clearSession = () =>
  run("readwrite", (s) => s.delete(KEY)).catch(() => {});
