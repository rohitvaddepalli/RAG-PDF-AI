const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

/**
 * Extract a human-readable error message from a failed Fetch Response.
 */
async function parseErrorDetail(res, fallback = 'Request failed') {
  try {
    const text = await res.text();
    if (!text) return fallback;

    try {
      const errJson = JSON.parse(text);
      if (typeof errJson?.detail === 'string' && errJson.detail.trim()) {
        return errJson.detail;
      }
      if (Array.isArray(errJson?.detail) && errJson.detail.length > 0) {
        return errJson.detail.map((item) => item?.msg || String(item)).join('; ');
      }
      if (typeof errJson?.message === 'string' && errJson.message.trim()) {
        return errJson.message;
      }
      return fallback;
    } catch {
      return text;
    }
  } catch {
    return fallback;
  }
}

/**
 * Execute a fetch request and parse JSON or throw a descriptive Error.
 */
async function requestJson(path, options, fallbackError) {
  const res = await fetch(`${API_BASE_URL}${path}`, options);
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, fallbackError));
  }
  return await res.json();
}

/**
 * Parse a single SSE frame block into `{ event, data }`.
 */
function parseSseFrame(rawFrame) {
  let eventName = 'message';
  const dataLines = [];

  for (const line of rawFrame.split('\n')) {
    if (!line || line.startsWith(':')) continue;

    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim() || 'message';
    } else if (line.startsWith('data:')) {
      const value = line.startsWith('data: ') ? line.slice(6) : line.slice(5);
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  const rawData = dataLines.join('\n');
  let data = rawData;
  try {
    data = JSON.parse(rawData);
  } catch {
    // Keep raw string when payload is not JSON.
  }

  return { event: eventName, data };
}

export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/health`);
    if (!res.ok) throw new Error(`HTTP error ${res.status}`);
    return await res.json();
  } catch (err) {
    return { status: 'offline', error: err.message };
  }
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append('file', file);

  return await requestJson(
    '/api/upload',
    { method: 'POST', body: formData },
    'Upload failed',
  );
}

export async function uploadPdfAsync(file) {
  const formData = new FormData();
  formData.append('file', file);

  return await requestJson(
    '/api/upload?async=true',
    { method: 'POST', body: formData },
    'Upload failed',
  );
}

export async function listDocuments() {
  return await requestJson('/api/documents', undefined, 'Failed to fetch documents');
}

export async function getDocumentStatus(documentId) {
  return await requestJson(
    `/api/documents/${encodeURIComponent(documentId)}/status`,
    undefined,
    'Failed to fetch document status',
  );
}

export async function deleteDocument(documentId) {
  return await requestJson(
    `/api/documents/${encodeURIComponent(documentId)}`,
    { method: 'DELETE' },
    'Failed to delete document',
  );
}

export function getDocumentFileUrl(documentId) {
  return `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}/file`;
}

export async function listConversations() {
  return await requestJson('/api/conversations', undefined, 'Failed to fetch conversations');
}

export async function getConversation(conversationId) {
  return await requestJson(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    undefined,
    'Failed to fetch conversation',
  );
}

export async function deleteConversation(conversationId) {
  return await requestJson(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    { method: 'DELETE' },
    'Failed to delete conversation',
  );
}

export async function askQuestion(documentId, question, topK = 4) {
  return await requestJson(
    '/api/ask',
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        document_id: documentId,
        question: question.trim(),
        top_k: topK,
      }),
    },
    'Failed to answer question',
  );
}

/**
 * Stream a grounded answer over Server-Sent Events (`POST /api/ask/stream`).
 */
export async function askQuestionStream({
  documentId,
  documentIds,
  question,
  conversationId,
  topK = 4,
  onMeta,
  onToken,
  onDone,
  onError,
  signal,
}) {
  const payload = {
    question: question.trim(),
    top_k: topK,
  };
  if (documentId) payload.document_id = documentId;
  if (Array.isArray(documentIds) && documentIds.length > 0) {
    payload.document_ids = documentIds;
  }
  if (conversationId) payload.conversation_id = conversationId;

  let reader;
  try {
    const res = await fetch(`${API_BASE_URL}/api/ask/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(payload),
      signal,
    });

    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, 'Failed to stream answer'));
    }

    if (!res.body) {
      throw new Error('Streaming response body is unavailable');
    }

    reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let donePayload = null;
    let streamError = null;

    const dispatchFrame = (rawFrame) => {
      if (!rawFrame || !rawFrame.trim()) return;
      const parsed = parseSseFrame(rawFrame);
      if (!parsed) return;

      const { event, data } = parsed;
      if (event === 'meta') {
        onMeta?.(data);
      } else if (event === 'token') {
        onToken?.(data?.text ?? '', data);
      } else if (event === 'done') {
        donePayload = data;
        onDone?.(data);
      } else if (event === 'error') {
        streamError = new Error(data?.detail || 'Streaming error');
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer = (buffer + decoder.decode()).replace(/\r\n/g, '\n');
        if (buffer.trim()) {
          dispatchFrame(buffer);
        }
        break;
      }

      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n');

      let boundaryIndex = buffer.indexOf('\n\n');
      while (boundaryIndex !== -1) {
        const rawFrame = buffer.slice(0, boundaryIndex);
        buffer = buffer.slice(boundaryIndex + 2);
        dispatchFrame(rawFrame);
        if (streamError) break;
        boundaryIndex = buffer.indexOf('\n\n');
      }

      if (streamError) {
        throw streamError;
      }
    }

    if (streamError) {
      throw streamError;
    }

    return donePayload;
  } catch (err) {
    if (err?.name === 'AbortError') {
      return null;
    }
    if (onError) {
      onError(err);
      return null;
    }
    throw err;
  } finally {
    if (reader) {
      try {
        reader.releaseLock();
      } catch {
        // Reader may already be closed/released.
      }
    }
  }
}
