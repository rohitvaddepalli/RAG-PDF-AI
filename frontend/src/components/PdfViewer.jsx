import React, { useEffect, useRef, useState } from 'react';
import * as pdfjsLib from 'pdfjs-dist';
import { ChevronLeft, ChevronRight, X, FileText, Loader2, AlertCircle } from 'lucide-react';
import { getDocumentFileUrl } from '../api';

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url,
).toString();

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'with', 'this', 'from', 'are', 'was', 'were',
  'have', 'has', 'had', 'not', 'but', 'can', 'will', 'all', 'any', 'our',
  'its', 'into', 'out', 'use', 'used', 'using', 'such', 'than', 'then',
  'when', 'where', 'which', 'who', 'what', 'how', 'more', 'most', 'also',
]);

const HORIZONTAL_PADDING_PX = 36;
const MIN_VIEWPORT_SCALE = 0.5;
const MAX_VIEWPORT_SCALE = 2.0;

function normalizeText(value) {
  return (value || '').toLowerCase().replace(/\s+/g, ' ').trim();
}

function extractContentKeywords(normalizedText) {
  return normalizedText
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((word) => word.length >= 4 && !STOP_WORDS.has(word));
}

function extractHighlightTokens(highlightText) {
  const normalized = normalizeText(highlightText);
  if (!normalized) return { full: '', keywords: [] };

  return {
    full: normalized,
    keywords: Array.from(new Set(extractContentKeywords(normalized))),
  };
}

function isSpanHighlighted(itemText, highlightTokens) {
  if (!highlightTokens.full) return false;
  const cleanItem = normalizeText(itemText);
  if (cleanItem.length < 3) return false;

  if (cleanItem.length >= 5 && highlightTokens.full.includes(cleanItem)) {
    return true;
  }

  const itemWords = extractContentKeywords(cleanItem);
  if (itemWords.length === 0) return false;

  const matchCount = itemWords.filter((word) =>
    highlightTokens.keywords.includes(word),
  ).length;

  if (itemWords.length === 1) {
    return matchCount === 1 && itemWords[0].length >= 5;
  }
  return matchCount >= 2 || (matchCount >= 1 && cleanItem.length >= 12);
}

function calculateFitScale(containerWidth, basePageWidth) {
  const availableWidth = Math.max(280, containerWidth - HORIZONTAL_PADDING_PX);
  const rawScale = availableWidth / basePageWidth;
  return Math.max(MIN_VIEWPORT_SCALE, Math.min(MAX_VIEWPORT_SCALE, rawScale));
}

function buildTextOverlays(textItems, viewport, highlightTokens, pageNumber) {
  const overlays = [];

  for (let i = 0; i < textItems.length; i++) {
    const item = textItems[i];
    if (!item?.str || !item.str.trim()) continue;

    const transformedMatrix = pdfjsLib.Util.transform(viewport.transform, item.transform);
    const fontHeight =
      Math.hypot(transformedMatrix[2], transformedMatrix[3]) ||
      Math.hypot(transformedMatrix[0], transformedMatrix[1]) ||
      12;

    overlays.push({
      id: `${pageNumber}-${i}`,
      str: item.str,
      left: transformedMatrix[4],
      top: transformedMatrix[5] - fontHeight,
      width: Math.max(4, (item.width || 0) * viewport.scale),
      height: Math.max(10, fontHeight * 1.15),
      fontSize: fontHeight,
      highlighted: isSpanHighlighted(item.str, highlightTokens),
    });
  }

  return overlays;
}

export default function PdfViewer({
  documentId,
  fileName = 'Document.pdf',
  targetPage = 1,
  jumpKey = 0,
  highlightText = '',
  onClose,
}) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);
  const highlightRef = useRef(null);

  const [docState, setDocState] = useState({
    docId: null,
    pdfDoc: null,
    numPages: 0,
    error: null,
  });
  const [pageNumber, setPageNumber] = useState(Math.max(1, targetPage || 1));
  const [prevTargetPage, setPrevTargetPage] = useState(targetPage);
  const [prevJumpKey, setPrevJumpKey] = useState(jumpKey);
  const [prevDocId, setPrevDocId] = useState(documentId);
  const [renderingPage, setRenderingPage] = useState(false);
  const [renderError, setRenderError] = useState(null);
  const [containerWidth, setContainerWidth] = useState(540);
  const [pageSize, setPageSize] = useState({ width: 0, height: 0 });
  const [textOverlays, setTextOverlays] = useState([]);

  const pdfDoc = docState.docId === documentId ? docState.pdfDoc : null;
  const numPages = docState.docId === documentId ? docState.numPages : 0;
  const loadingDoc = Boolean(documentId && docState.docId !== documentId);
  const error = docState.docId === documentId ? docState.error || renderError : null;

  // Sync displayed page during render whenever a citation jump targets a page or document.
  if (
    targetPage !== prevTargetPage ||
    jumpKey !== prevJumpKey ||
    documentId !== prevDocId
  ) {
    setPrevTargetPage(targetPage);
    setPrevJumpKey(jumpKey);
    setPrevDocId(documentId);
    const nextPage = Math.max(1, targetPage || 1);
    setPageNumber(numPages > 0 ? Math.min(nextPage, numPages) : nextPage);
  }

  const effectivePageNumber =
    numPages > 0 ? Math.min(Math.max(1, pageNumber), numPages) : Math.max(1, pageNumber);

  // Measure available width for responsive PDF scaling.
  useEffect(() => {
    const containerEl = containerRef.current;
    if (!containerEl) return;

    const updateWidth = () => {
      if (containerEl.clientWidth > 0) {
        setContainerWidth(containerEl.clientWidth);
      }
    };

    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(containerEl);
    return () => observer.disconnect();
  }, []);

  // Load PDF document when documentId changes.
  useEffect(() => {
    if (!documentId) return;

    let cancelled = false;
    let loadedDoc = null;
    const url = getDocumentFileUrl(documentId);
    const loadingTask = pdfjsLib.getDocument(url);

    loadingTask.promise
      .then((loadedPdf) => {
        if (cancelled) {
          Promise.resolve(loadedPdf.destroy()).catch(() => {});
          return;
        }
        loadedDoc = loadedPdf;
        setRenderError(null);
        setDocState({
          docId: documentId,
          pdfDoc: loadedPdf,
          numPages: loadedPdf.numPages,
          error: null,
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setDocState({
          docId: documentId,
          pdfDoc: null,
          numPages: 0,
          error: err?.message || 'Failed to load PDF document.',
        });
      });

    return () => {
      cancelled = true;
      loadingTask.destroy().catch(() => {});
      if (loadedDoc) {
        Promise.resolve(loadedDoc.destroy()).catch(() => {});
      }
    };
  }, [documentId]);

  // Render the active page onto canvas and compute positioned text overlay spans.
  useEffect(() => {
    if (!pdfDoc || !effectivePageNumber) return;

    let cancelled = false;
    let renderTask = null;

    const renderPage = async () => {
      try {
        const page = await pdfDoc.getPage(effectivePageNumber);
        if (cancelled) return;

        setRenderingPage(true);
        setRenderError(null);

        const baseViewport = page.getViewport({ scale: 1 });
        const scale = calculateFitScale(containerWidth, baseViewport.width);
        const viewport = page.getViewport({ scale });

        const canvas = canvasRef.current;
        if (!canvas) return;

        const outputScale = window.devicePixelRatio || 1;
        canvas.width = Math.floor(viewport.width * outputScale);
        canvas.height = Math.floor(viewport.height * outputScale);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        setPageSize({
          width: Math.floor(viewport.width),
          height: Math.floor(viewport.height),
        });

        const renderContext = {
          canvasContext: canvas.getContext('2d'),
          viewport,
          transform: outputScale !== 1 ? [outputScale, 0, 0, outputScale, 0, 0] : null,
        };

        renderTask = page.render(renderContext);
        await renderTask.promise;
        if (cancelled) return;

        const textContent = await page.getTextContent();
        if (cancelled) return;

        const highlightTokens = extractHighlightTokens(highlightText);
        setTextOverlays(
          buildTextOverlays(textContent.items, viewport, highlightTokens, effectivePageNumber),
        );
      } catch (err) {
        if (cancelled || err?.name === 'RenderingCancelledException') {
          return;
        }
        setRenderError(err?.message || 'Failed to render PDF page.');
      } finally {
        if (!cancelled) {
          setRenderingPage(false);
        }
      }
    };

    renderPage();

    return () => {
      cancelled = true;
      if (renderTask) {
        try {
          renderTask.cancel();
        } catch {
          // Ignore cancellation errors.
        }
      }
    };
  }, [pdfDoc, effectivePageNumber, highlightText, containerWidth]);

  // Scroll first highlighted span into view when overlays update.
  useEffect(() => {
    if (highlightRef.current) {
      highlightRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [textOverlays]);

  const handlePrevPage = () => {
    setPageNumber(Math.max(1, effectivePageNumber - 1));
  };

  const handleNextPage = () => {
    setPageNumber(Math.min(numPages || 1, effectivePageNumber + 1));
  };

  const firstHighlightIndex = textOverlays.findIndex((span) => span.highlighted);

  return (
    <section className="pdf-viewer-pane" aria-label="PDF document viewer">
      <div className="pdf-viewer-header">
        <div className="pdf-viewer-title-group">
          <FileText size={16} className="icon" />
          <span className="pdf-viewer-filename" title={fileName}>
            {fileName}
          </span>
        </div>

        <div className="pdf-viewer-controls">
          <button
            type="button"
            className="btn btn-outline btn-sm pdf-nav-btn"
            onClick={handlePrevPage}
            disabled={loadingDoc || effectivePageNumber <= 1}
            aria-label="Previous page"
          >
            <ChevronLeft size={15} />
            <span>Prev</span>
          </button>

          <span className="pdf-page-indicator">
            Page {numPages > 0 ? effectivePageNumber : 0} of {numPages}
          </span>

          <button
            type="button"
            className="btn btn-outline btn-sm pdf-nav-btn"
            onClick={handleNextPage}
            disabled={loadingDoc || numPages === 0 || effectivePageNumber >= numPages}
            aria-label="Next page"
          >
            <span>Next</span>
            <ChevronRight size={15} />
          </button>

          <button
            type="button"
            className="pdf-close-btn"
            onClick={onClose}
            aria-label="Close PDF viewer"
            title="Close PDF viewer"
          >
            <X size={16} />
          </button>
        </div>
      </div>

      <div className="pdf-viewer-body" ref={containerRef}>
        {loadingDoc && (
          <div className="pdf-viewer-status">
            <Loader2 size={22} className="spinner" />
            <span>Loading PDF...</span>
          </div>
        )}

        {error && !loadingDoc && (
          <div className="alert alert-error pdf-viewer-error">
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
        )}

        {!loadingDoc && !error && pdfDoc && (
          <div
            className="pdf-page-stage"
            style={{
              width: pageSize.width ? `${pageSize.width}px` : 'auto',
              height: pageSize.height ? `${pageSize.height}px` : 'auto',
            }}
          >
            <canvas ref={canvasRef} className="pdf-canvas" />
            <div className="pdf-text-layer" aria-hidden="true">
              {textOverlays.map((span, idx) => (
                <span
                  key={span.id}
                  ref={idx === firstHighlightIndex ? highlightRef : null}
                  className={`pdf-text-span ${span.highlighted ? 'pdf-text-highlight' : ''}`}
                  style={{
                    left: `${span.left}px`,
                    top: `${span.top}px`,
                    width: `${span.width}px`,
                    height: `${span.height}px`,
                    fontSize: `${span.fontSize}px`,
                  }}
                >
                  {span.str}
                </span>
              ))}
            </div>
            {renderingPage && (
              <div className="pdf-rendering-badge">
                <Loader2 size={14} className="spinner" />
                <span>Rendering...</span>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
