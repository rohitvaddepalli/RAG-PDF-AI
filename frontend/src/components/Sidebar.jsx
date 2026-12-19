import React, { useRef } from 'react';
import {
  Plus,
  MessageSquare,
  Trash2,
  Upload,
  FileText,
  Layers,
  Loader2,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react';
import { formatShortDate, isDocumentPending, isDocumentReady } from '../utils';

function getProgressPercent(processedPages, pageCount) {
  if (!pageCount || pageCount <= 0) return 0;
  return Math.min(100, Math.max(0, Math.round(((processedPages || 0) / pageCount) * 100)));
}

function getProcessingLabel(doc, progressPercent) {
  if (doc.page_count > 0) {
    return `${doc.processed_pages || 0}/${doc.page_count} pages (${progressPercent}%)`;
  }
  return doc.status === 'queued' ? 'Queued...' : 'Processing...';
}

function handleRowKeyDown(event, onActivate) {
  // Ignore key presses originating from nested buttons (e.g., delete).
  if (event.target !== event.currentTarget) return;
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    onActivate?.();
  }
}

function ConversationListItem({ conversation, isActive, onSelect, onDelete }) {
  const conversationId = conversation.id ?? conversation.conversation_id;
  const title = conversation.title || 'New conversation';
  const dateLabel = formatShortDate(conversation.updated_at);

  return (
    <div
      role="button"
      tabIndex={0}
      aria-current={isActive ? 'page' : undefined}
      className={`sidebar-item conversation-item ${isActive ? 'active' : ''}`}
      onClick={() => onSelect?.(conversationId)}
      onKeyDown={(event) => handleRowKeyDown(event, () => onSelect?.(conversationId))}
    >
      <MessageSquare size={15} className="sidebar-item-icon" />
      <div className="sidebar-item-content">
        <span className="sidebar-item-title" title={title}>
          {title}
        </span>
        {dateLabel && <span className="sidebar-item-meta">{dateLabel}</span>}
      </div>
      <button
        type="button"
        className="sidebar-delete-btn"
        title="Delete conversation"
        aria-label={`Delete conversation ${conversation.title || 'thread'}`}
        onClick={(event) => {
          event.stopPropagation();
          onDelete?.(conversationId);
        }}
      >
        <Trash2 size={14} />
      </button>
    </div>
  );
}

function DocumentStatusIcon({ isProcessing, isFailed, isCompleted }) {
  if (isProcessing) return <Loader2 size={15} className="sidebar-item-icon spinner" />;
  if (isFailed) return <AlertCircle size={15} className="sidebar-item-icon error-icon" />;
  if (isCompleted) return <CheckCircle2 size={15} className="sidebar-item-icon success-icon" />;
  return <FileText size={15} className="sidebar-item-icon" />;
}

function DocumentListItem({ doc, isSelected, onSelect, onDelete }) {
  const isCompleted = isDocumentReady(doc);
  const isProcessing = isDocumentPending(doc);
  const isFailed = doc.status === 'failed';
  const progressPercent = getProgressPercent(doc.processed_pages, doc.page_count);
  const pageCount = doc.page_count ?? 0;
  const chunkCount = doc.chunk_count ?? 0;

  return (
    <div
      role="button"
      tabIndex={0}
      aria-pressed={isSelected}
      className={`sidebar-item document-item ${isSelected ? 'active' : ''} ${isFailed ? 'failed' : ''}`}
      onClick={() => onSelect?.(doc.document_id)}
      onKeyDown={(event) => handleRowKeyDown(event, () => onSelect?.(doc.document_id))}
    >
      <DocumentStatusIcon
        isProcessing={isProcessing}
        isFailed={isFailed}
        isCompleted={isCompleted}
      />

      <div className="sidebar-item-content">
        <span className="sidebar-item-title" title={doc.file_name}>
          {doc.file_name || 'Untitled.pdf'}
        </span>

        {isCompleted && (
          <span className="sidebar-item-meta">
            {pageCount} page{pageCount === 1 ? '' : 's'} • {chunkCount} chunk
            {chunkCount === 1 ? '' : 's'}
          </span>
        )}

        {isProcessing && (
          <div className="doc-progress">
            <div
              className="doc-progress-bar"
              role="progressbar"
              aria-valuenow={progressPercent}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="doc-progress-fill"
                style={{ width: `${progressPercent}%` }}
              />
            </div>
            <span className="sidebar-item-meta">
              {getProcessingLabel(doc, progressPercent)}
            </span>
          </div>
        )}

        {isFailed && (
          <span className="sidebar-item-meta doc-error-text" title={doc.error_message}>
            {doc.error_message || 'Processing failed'}
          </span>
        )}
      </div>

      <button
        type="button"
        className="sidebar-delete-btn"
        title="Delete document"
        aria-label={`Delete document ${doc.file_name || 'PDF'}`}
        onClick={(event) => {
          event.stopPropagation();
          onDelete?.(doc.document_id);
        }}
      >
        <Trash2 size={14} />
      </button>
    </div>
  );
}

export default function Sidebar({
  conversations = [],
  activeConversationId = null,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  documents = [],
  selectedScope = 'all',
  onSelectScope,
  onDeleteDocument,
  onUploadFile,
  isUploading = false,
}) {
  const fileInputRef = useRef(null);

  const completedDocs = documents.filter(isDocumentReady);
  const hasCompletedDocs = completedDocs.length > 0;

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadFile?.(file);
    }
    // Clear input so selecting the same file again still triggers onChange.
    event.target.value = '';
  };

  return (
    <aside className="sidebar" aria-label="Workspace navigation">
      <div className="sidebar-header">
        <button
          type="button"
          className="btn btn-primary sidebar-new-chat-btn"
          onClick={onNewChat}
        >
          <Plus size={16} />
          <span>New Chat</span>
        </button>
      </div>

      <section className="sidebar-section sidebar-conversations-section">
        <div className="sidebar-section-header">
          <h2 className="sidebar-section-title">Conversations</h2>
          <span className="sidebar-count">{conversations.length}</span>
        </div>

        <div className="sidebar-scroll-list conversation-list" role="list">
          {conversations.length === 0 ? (
            <p className="sidebar-empty">No conversations yet. Start a new chat.</p>
          ) : (
            conversations.map((conversation) => {
              const conversationId = conversation.id ?? conversation.conversation_id;
              return (
                <ConversationListItem
                  key={conversationId}
                  conversation={conversation}
                  isActive={conversationId === activeConversationId}
                  onSelect={onSelectConversation}
                  onDelete={onDeleteConversation}
                />
              );
            })
          )}
        </div>
      </section>

      <section className="sidebar-section sidebar-documents-section">
        <div className="sidebar-section-header">
          <h2 className="sidebar-section-title">Document Library</h2>
          <span className="sidebar-count">{documents.length}</span>
        </div>

        <div className="sidebar-upload-wrapper">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            style={{ display: 'none' }}
            onChange={handleFileChange}
            disabled={isUploading}
          />
          <button
            type="button"
            className="btn btn-outline sidebar-upload-btn"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {isUploading ? <Loader2 size={15} className="spinner" /> : <Upload size={15} />}
            <span>{isUploading ? 'Uploading PDF...' : 'Upload PDF'}</span>
          </button>
        </div>

        <button
          type="button"
          className={`sidebar-item scope-all-btn ${selectedScope === 'all' ? 'active' : ''} ${!hasCompletedDocs ? 'muted' : ''}`}
          disabled={!hasCompletedDocs}
          aria-pressed={selectedScope === 'all'}
          onClick={() => onSelectScope?.('all')}
        >
          <Layers size={15} className="sidebar-item-icon" />
          <div className="sidebar-item-content">
            <span className="sidebar-item-title">All Documents</span>
            <span className="sidebar-item-meta">
              {hasCompletedDocs
                ? `${completedDocs.length} ready for Q&A`
                : 'No completed PDFs'}
            </span>
          </div>
        </button>

        <div className="sidebar-scroll-list document-list" role="list">
          {documents.length === 0 ? (
            <p className="sidebar-empty">Upload a PDF to build your library.</p>
          ) : (
            documents.map((doc) => (
              <DocumentListItem
                key={doc.document_id}
                doc={doc}
                isSelected={selectedScope === doc.document_id}
                onSelect={onSelectScope}
                onDelete={onDeleteDocument}
              />
            ))
          )}
        </div>
      </section>
    </aside>
  );
}
