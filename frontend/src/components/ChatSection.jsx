import React, { useEffect, useRef, useState } from 'react';
import {
  MessageSquare,
  Send,
  Sparkles,
  BookOpen,
  Loader2,
  Bookmark,
  Check,
  Square,
  FileText,
} from 'lucide-react';
import { askQuestionStream } from '../api';
import FormattedAnswer from './FormattedAnswer';

const QUICK_PROMPTS = [
  'Summarize the key takeaways and main points.',
  'What are the primary findings, metrics, or conclusions?',
  'What action items or recommendations are outlined?',
];

function formatMessageTime(ts) {
  if (!ts) return '';
  const ms = typeof ts === 'number' && ts < 1e12 ? ts * 1000 : ts;
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export default function ChatSection({
  selectedScope = 'all',
  documents = [],
  conversationId = null,
  messages = [],
  streamResetToken = 0,
  onMessagesChange,
  onConversationCreated,
  onCitationClick,
}) {
  const [question, setQuestion] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState(null);
  const [prevStreamResetToken, setPrevStreamResetToken] = useState(streamResetToken);

  if (streamResetToken !== prevStreamResetToken) {
    setPrevStreamResetToken(streamResetToken);
    setIsStreaming(false);
    setError(null);
  }

  const abortControllerRef = useRef(null);
  const messagesEndRef = useRef(null);

  const completedDocs = documents.filter(
    (doc) => doc.status === 'completed' || doc.status === 'ready',
  );
  const selectedDoc =
    selectedScope !== 'all'
      ? documents.find((doc) => doc.document_id === selectedScope)
      : null;

  const isSelectedDocReady =
    selectedScope === 'all'
      ? completedDocs.length > 0
      : Boolean(
          selectedDoc &&
            (selectedDoc.status === 'completed' || selectedDoc.status === 'ready'),
        );

  const isMultiDocMode = selectedScope === 'all';
  const scopeLabel = isMultiDocMode
    ? `All Documents (${completedDocs.length})`
    : selectedDoc?.file_name || 'Selected Document';

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isStreaming]);

  useEffect(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
  }, [streamResetToken]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsStreaming(false);
  };

  const handleSubmit = async (e) => {
    if (e) e.preventDefault();
    const cleanQ = question.trim();
    if (!cleanQ || !isSelectedDocReady || isStreaming) return;

    setError(null);
    setQuestion('');
    setIsStreaming(true);

    const userMsgId = `user-${Date.now()}`;
    const assistantMsgId = `assistant-${Date.now() + 1}`;
    const nowSec = Date.now() / 1000;

    onMessagesChange?.((prev) => [
      ...prev,
      {
        id: userMsgId,
        role: 'user',
        content: cleanQ,
        created_at: nowSec,
      },
      {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        sources: [],
        isStreaming: true,
        created_at: nowSec,
      },
    ]);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    let activeConvId = conversationId;
    let streamErrored = false;

    const updateAssistantMessage = (updater) => {
      onMessagesChange?.((prev) =>
        prev.map((msg) => (msg.id === assistantMsgId ? updater(msg) : msg)),
      );
    };

    try {
      await askQuestionStream({
        documentId: isMultiDocMode ? undefined : selectedScope,
        documentIds: isMultiDocMode ? completedDocs.map((d) => d.document_id) : undefined,
        question: cleanQ,
        conversationId: activeConvId || undefined,
        signal: controller.signal,
        onMeta: (meta) => {
          if (controller.signal.aborted) return;
          if (meta?.conversation_id && meta.conversation_id !== activeConvId) {
            activeConvId = meta.conversation_id;
            onConversationCreated?.(meta.conversation_id);
          }
          updateAssistantMessage((msg) => ({
            ...msg,
            sources: Array.isArray(meta?.sources) ? meta.sources : msg.sources,
            cached: Boolean(meta?.cached),
          }));
        },
        onToken: (tokenText) => {
          if (controller.signal.aborted || !tokenText) return;
          updateAssistantMessage((msg) => ({
            ...msg,
            content: `${msg.content || ''}${tokenText}`,
          }));
        },
        onDone: (doneData) => {
          if (controller.signal.aborted) return;
          if (doneData?.conversation_id && doneData.conversation_id !== activeConvId) {
            activeConvId = doneData.conversation_id;
            onConversationCreated?.(doneData.conversation_id);
          } else if (activeConvId) {
            onConversationCreated?.(activeConvId);
          }
          updateAssistantMessage((msg) => ({
            ...msg,
            content: doneData?.answer ?? msg.content,
            sources: Array.isArray(doneData?.sources) ? doneData.sources : msg.sources,
            cached: Boolean(doneData?.cached),
            isStreaming: false,
          }));
        },
        onError: (err) => {
          if (controller.signal.aborted) return;
          streamErrored = true;
          const errMessage = err?.message || 'Failed to stream answer from the document.';
          setError(errMessage);
          updateAssistantMessage((msg) => ({
            ...msg,
            content: msg.content || `Error: ${errMessage}`,
            isStreaming: false,
            isError: true,
          }));
        },
      });

      if (!controller.signal.aborted && !streamErrored) {
        updateAssistantMessage((msg) => (msg.isStreaming ? { ...msg, isStreaming: false } : msg));
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (!controller.signal.aborted) {
        setIsStreaming(false);
      }
    }
  };

  const handleQuickPrompt = (promptText) => {
    setQuestion(promptText);
  };

  return (
    <section className="chat-pane" aria-label="Document Q&A chat">
      <div className="card chat-card">
        <div className="section-header chat-pane-header">
          <div className="chat-title-group">
            <h2 className="section-title">
              <MessageSquare className="icon" size={20} />
              <span>Ask Questions</span>
            </h2>
            <span className="chat-scope-badge" title={scopeLabel}>
              {scopeLabel}
            </span>
          </div>
          {isSelectedDocReady && (
            <span className="badge badge-success">
              <Check size={12} /> Ready
            </span>
          )}
        </div>

        {documents.length === 0 ? (
          <div className="overlay-notice chat-empty-upload-prompt">
            <BookOpen size={24} />
            <div>
              <strong>No PDFs uploaded yet</strong>
              <p>Upload a PDF in the sidebar to start asking grounded questions.</p>
            </div>
          </div>
        ) : !isSelectedDocReady ? (
          <div className="overlay-notice">
            <Loader2 size={20} className="spinner" />
            <p>
              {selectedDoc?.status === 'failed'
                ? 'Selected document failed processing. Choose another PDF or re-upload.'
                : 'Waiting for document ingestion to finish before querying...'}
            </p>
          </div>
        ) : null}

        {messages.length === 0 && isSelectedDocReady && (
          <div className="quick-prompts">
            <span className="prompt-label">Quick Prompts:</span>
            <div className="prompt-chips">
              {QUICK_PROMPTS.map((prompt, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="chip"
                  disabled={!isSelectedDocReady || isStreaming}
                  onClick={() => handleQuickPrompt(prompt)}
                >
                  <Sparkles size={12} />
                  <span>{prompt}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {error && (
          <div className="alert alert-error">
            <span>{error}</span>
          </div>
        )}

        <div className="chat-messages-scroll">
          {messages.length === 0 && isSelectedDocReady && !isStreaming && (
            <div className="empty-history">
              <p>
                Ask anything about <strong>{scopeLabel}</strong>. Citations will open inline in the
                PDF viewer.
              </p>
            </div>
          )}

          {messages.map((msg) => {
            if (msg.role === 'user') {
              return (
                <div key={msg.id} className="chat-message chat-message-user">
                  <div className="query-row">
                    <span className="query-badge">Q:</span>
                    <span className="query-text">{msg.content}</span>
                    <span className="query-time">{formatMessageTime(msg.created_at)}</span>
                  </div>
                </div>
              );
            }

            const sources = Array.isArray(msg.sources) ? msg.sources : [];
            const showTypingIndicator = msg.isStreaming && !msg.content;

            return (
              <div key={msg.id} className="answer-card chat-message chat-message-assistant">
                <div className="answer-body">
                  {showTypingIndicator ? (
                    <div className="streaming-indicator">
                      <Loader2 className="spinner" size={16} />
                      <span>Retrieving relevant chunks & streaming grounded answer...</span>
                    </div>
                  ) : (
                    <div className="answer-content">
                      <FormattedAnswer text={msg.content || ''} />
                      {msg.isStreaming && <span className="streaming-cursor" aria-hidden="true" />}
                    </div>
                  )}
                </div>

                {sources.length > 0 && (
                  <div className="sources-container">
                    <div className="sources-title">
                      <Bookmark size={14} />
                      <span>Source References ({sources.length})</span>
                    </div>
                    <div className="sources-grid">
                      {sources.map((src, sIdx) => {
                        const targetDocId =
                          src.document_id || (!isMultiDocMode ? selectedScope : null);
                        const canOpen = Boolean(targetDocId);
                        const matchPct =
                          typeof src.score === 'number'
                            ? Math.max(0, Math.min(100, Math.round(src.score * 100)))
                            : null;

                        return (
                          <div key={sIdx} className="source-card">
                            <div className="source-meta">
                              <button
                                type="button"
                                className="page-pill citation-pill-btn"
                                disabled={!canOpen}
                                title={
                                  canOpen
                                    ? `Jump to page ${src.page} in PDF viewer`
                                    : 'Document reference unavailable'
                                }
                                onClick={() =>
                                  onCitationClick?.({
                                    documentId: targetDocId,
                                    fileName: src.file_name,
                                    page: src.page,
                                    snippet: src.snippet,
                                  })
                                }
                              >
                                <span>Page {src.page}</span>
                              </button>

                              {isMultiDocMode && src.file_name && (
                                <button
                                  type="button"
                                  className="doc-pill citation-pill-btn"
                                  disabled={!canOpen}
                                  title={src.file_name}
                                  onClick={() =>
                                    onCitationClick?.({
                                      documentId: targetDocId,
                                      fileName: src.file_name,
                                      page: src.page,
                                      snippet: src.snippet,
                                    })
                                  }
                                >
                                  <FileText size={11} />
                                  <span className="doc-pill-name">{src.file_name}</span>
                                </button>
                              )}

                              {matchPct !== null && (
                                <span className="score-pill">{matchPct}% match</span>
                              )}
                            </div>
                            {src.snippet && <div className="source-snippet">"{src.snippet}"</div>}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
          <div ref={messagesEndRef} />
        </div>

        <form onSubmit={handleSubmit} className="ask-form chat-composer">
          <div className="input-group">
            <textarea
              className="text-input"
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={
                isSelectedDocReady
                  ? `Ask anything about ${scopeLabel}...`
                  : 'Upload and process a PDF to start asking questions...'
              }
              disabled={!isSelectedDocReady || isStreaming}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmit();
                }
              }}
            />
            {isStreaming ? (
              <button
                type="button"
                className="btn btn-secondary send-btn"
                onClick={handleStopStreaming}
              >
                <Square size={16} />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                className="btn btn-primary send-btn"
                disabled={!isSelectedDocReady || !question.trim()}
              >
                <Send size={18} />
                <span>Ask</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </section>
  );
}
