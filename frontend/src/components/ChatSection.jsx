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
import { formatTimeOfDay, isDocumentReady } from '../utils';
import FormattedAnswer from './FormattedAnswer';

const QUICK_PROMPTS = [
  'Summarize the key takeaways and main points.',
  'What are the primary findings, metrics, or conclusions?',
  'What action items or recommendations are outlined?',
];

function createTurnMessages(questionText, nowSeconds) {
  const userMessageId = `user-${Date.now()}`;
  const assistantMessageId = `assistant-${Date.now() + 1}`;
  return {
    assistantMessageId,
    messages: [
      {
        id: userMessageId,
        role: 'user',
        content: questionText,
        created_at: nowSeconds,
      },
      {
        id: assistantMessageId,
        role: 'assistant',
        content: '',
        sources: [],
        isStreaming: true,
        created_at: nowSeconds,
      },
    ],
  };
}

function StatusNotice({ documentCount, isSelectedDocReady, selectedDocStatus }) {
  if (documentCount === 0) {
    return (
      <div className="overlay-notice chat-empty-upload-prompt">
        <BookOpen size={24} />
        <div>
          <strong>No PDFs uploaded yet</strong>
          <p>Upload a PDF in the sidebar to start asking grounded questions.</p>
        </div>
      </div>
    );
  }
  if (isSelectedDocReady) {
    return null;
  }
  return (
    <div className="overlay-notice">
      <Loader2 size={20} className="spinner" />
      <p>
        {selectedDocStatus === 'failed'
          ? 'Selected document failed processing. Choose another PDF or re-upload.'
          : 'Waiting for document ingestion to finish before querying...'}
      </p>
    </div>
  );
}

function QuickPromptBar({ disabled, onSelectPrompt }) {
  return (
    <div className="quick-prompts">
      <span className="prompt-label">Quick Prompts:</span>
      <div className="prompt-chips">
        {QUICK_PROMPTS.map((prompt, idx) => (
          <button
            key={idx}
            type="button"
            className="chip"
            disabled={disabled}
            onClick={() => onSelectPrompt(prompt)}
          >
            <Sparkles size={12} />
            <span>{prompt}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function SourceCard({ source, isMultiDocMode, selectedScope, onCitationClick }) {
  const targetDocId = source.document_id || (!isMultiDocMode ? selectedScope : null);
  const canOpen = Boolean(targetDocId);
  const matchPercent =
    typeof source.score === 'number'
      ? Math.max(0, Math.min(100, Math.round(source.score * 100)))
      : null;

  const openCitation = () =>
    onCitationClick?.({
      documentId: targetDocId,
      fileName: source.file_name,
      page: source.page,
      snippet: source.snippet,
    });

  return (
    <div className="source-card">
      <div className="source-meta">
        <button
          type="button"
          className="page-pill citation-pill-btn"
          disabled={!canOpen}
          title={
            canOpen
              ? `Jump to page ${source.page} in PDF viewer`
              : 'Document reference unavailable'
          }
          onClick={openCitation}
        >
          <span>Page {source.page}</span>
        </button>

        {isMultiDocMode && source.file_name && (
          <button
            type="button"
            className="doc-pill citation-pill-btn"
            disabled={!canOpen}
            title={source.file_name}
            onClick={openCitation}
          >
            <FileText size={11} />
            <span className="doc-pill-name">{source.file_name}</span>
          </button>
        )}

        {matchPercent !== null && (
          <span className="score-pill">{matchPercent}% match</span>
        )}
      </div>
      {source.snippet && <div className="source-snippet">"{source.snippet}"</div>}
    </div>
  );
}

function ChatMessageItem({ message, isMultiDocMode, selectedScope, onCitationClick }) {
  if (message.role === 'user') {
    return (
      <div className="chat-message chat-message-user">
        <div className="query-row">
          <span className="query-badge">Q:</span>
          <span className="query-text">{message.content}</span>
          <span className="query-time">{formatTimeOfDay(message.created_at)}</span>
        </div>
      </div>
    );
  }

  const sources = Array.isArray(message.sources) ? message.sources : [];
  const showTypingIndicator = message.isStreaming && !message.content;

  return (
    <div className="answer-card chat-message chat-message-assistant">
      <div className="answer-body">
        {showTypingIndicator ? (
          <div className="streaming-indicator">
            <Loader2 className="spinner" size={16} />
            <span>Retrieving relevant chunks & streaming grounded answer...</span>
          </div>
        ) : (
          <div className="answer-content">
            <FormattedAnswer text={message.content || ''} />
            {message.isStreaming && (
              <span className="streaming-cursor" aria-hidden="true" />
            )}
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
            {sources.map((source, sourceIndex) => (
              <SourceCard
                key={sourceIndex}
                source={source}
                isMultiDocMode={isMultiDocMode}
                selectedScope={selectedScope}
                onCitationClick={onCitationClick}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function ChatSection({
  selectedScope = 'all',
  documents = [],
  conversationId = null,
  messages = [],
  isLoadingConversation = false,
  streamResetToken = 0,
  onMessagesChange,
  onConversationCreated,
  onCitationClick,
}) {
  const [question, setQuestion] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState(null);
  const [prevStreamResetToken, setPrevStreamResetToken] = useState(streamResetToken);

  // Reset transient UI state synchronously during render when switching conversations.
  if (streamResetToken !== prevStreamResetToken) {
    setPrevStreamResetToken(streamResetToken);
    setIsStreaming(false);
    setError(null);
  }

  const abortControllerRef = useRef(null);
  const messagesEndRef = useRef(null);

  const isMultiDocMode = selectedScope === 'all';
  const completedDocs = documents.filter(isDocumentReady);
  const selectedDoc = isMultiDocMode
    ? null
    : documents.find((doc) => doc.document_id === selectedScope);

  const isSelectedDocReady = isMultiDocMode
    ? completedDocs.length > 0
    : isDocumentReady(selectedDoc);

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

  const handleSubmit = async (event) => {
    if (event) event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || !isSelectedDocReady || isStreaming || isLoadingConversation) return;

    setError(null);
    setQuestion('');
    setIsStreaming(true);

    const { assistantMessageId, messages: newTurnMessages } = createTurnMessages(
      trimmedQuestion,
      Date.now() / 1000,
    );
    onMessagesChange?.((prev) => [...prev, ...newTurnMessages]);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    let activeConversationId = conversationId;
    let streamErrored = false;

    const updateAssistantMessage = (updater) => {
      onMessagesChange?.((prev) =>
        prev.map((message) =>
          message.id === assistantMessageId ? updater(message) : message,
        ),
      );
    };

    try {
      await askQuestionStream({
        documentId: isMultiDocMode ? undefined : selectedScope,
        documentIds: isMultiDocMode ? completedDocs.map((doc) => doc.document_id) : undefined,
        question: trimmedQuestion,
        conversationId: activeConversationId || undefined,
        signal: controller.signal,
        onMeta: (meta) => {
          if (controller.signal.aborted) return;
          if (meta?.conversation_id && meta.conversation_id !== activeConversationId) {
            activeConversationId = meta.conversation_id;
            onConversationCreated?.(meta.conversation_id);
          }
          updateAssistantMessage((message) => ({
            ...message,
            sources: Array.isArray(meta?.sources) ? meta.sources : message.sources,
            cached: Boolean(meta?.cached),
          }));
        },
        onToken: (tokenText) => {
          if (controller.signal.aborted || !tokenText) return;
          updateAssistantMessage((message) => ({
            ...message,
            content: `${message.content || ''}${tokenText}`,
          }));
        },
        onDone: (doneData) => {
          if (controller.signal.aborted) return;
          if (doneData?.conversation_id && doneData.conversation_id !== activeConversationId) {
            activeConversationId = doneData.conversation_id;
            onConversationCreated?.(doneData.conversation_id);
          } else if (activeConversationId) {
            onConversationCreated?.(activeConversationId);
          }
          updateAssistantMessage((message) => ({
            ...message,
            content: doneData?.answer ?? message.content,
            sources: Array.isArray(doneData?.sources) ? doneData.sources : message.sources,
            cached: Boolean(doneData?.cached),
            isStreaming: false,
          }));
        },
        onError: (err) => {
          if (controller.signal.aborted) return;
          streamErrored = true;
          const errorMessage = err?.message || 'Failed to stream answer from the document.';
          setError(errorMessage);
          updateAssistantMessage((message) => ({
            ...message,
            content: message.content || `Error: ${errorMessage}`,
            isStreaming: false,
            isError: true,
          }));
        },
      });

      if (!controller.signal.aborted && !streamErrored) {
        updateAssistantMessage((message) =>
          message.isStreaming ? { ...message, isStreaming: false } : message,
        );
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

        <StatusNotice
          documentCount={documents.length}
          isSelectedDocReady={isSelectedDocReady}
          selectedDocStatus={selectedDoc?.status}
        />

        {messages.length === 0 && isSelectedDocReady && (
          <QuickPromptBar
            disabled={!isSelectedDocReady || isStreaming || isLoadingConversation}
            onSelectPrompt={setQuestion}
          />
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

          {messages.map((message) => (
            <ChatMessageItem
              key={message.id}
              message={message}
              isMultiDocMode={isMultiDocMode}
              selectedScope={selectedScope}
              onCitationClick={onCitationClick}
            />
          ))}
          <div ref={messagesEndRef} />
        </div>

        <form onSubmit={handleSubmit} className="ask-form chat-composer">
          <div className="input-group">
            <textarea
              className="text-input"
              rows={2}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={
                isLoadingConversation
                  ? 'Loading conversation...'
                  : isSelectedDocReady
                    ? `Ask anything about ${scopeLabel}...`
                    : 'Upload and process a PDF to start asking questions...'
              }
              disabled={!isSelectedDocReady || isStreaming || isLoadingConversation}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault();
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
                disabled={!isSelectedDocReady || isLoadingConversation || !question.trim()}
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
