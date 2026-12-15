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

function formatTimestamp(ts) {
  if (!ts) return '';
  const ms = typeof ts === 'number' && ts < 1e12 ? ts * 1000 : ts;
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

function getProgressPercent(processedPages, pageCount) {
  if (!pageCount || pageCount <= 0) return 0;
  return Math.min(100, Math.max(0, Math.round(((processedPages || 0) / pageCount) * 100)));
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

  const completedDocs = documents.filter(
    (doc) => doc.status === 'completed' || doc.status === 'ready',
  );
  const hasCompletedDocs = completedDocs.length > 0;

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile?.(file);
    }
    e.target.value = '';
  };

  const handleRowKeyDown = (e, callback) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      callback?.();
    }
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
            conversations.map((conv) => {
              const convId = conv.id ?? conv.conversation_id;
              const isActive = convId === activeConversationId;
              const timestamp = formatTimestamp(conv.updated_at);

              return (
                <div
                  key={convId}
                  role="button"
                  tabIndex={0}
                  aria-current={isActive ? 'page' : undefined}
                  className={`sidebar-item conversation-item ${isActive ? 'active' : ''}`}
                  onClick={() => onSelectConversation?.(convId)}
                  onKeyDown={(e) => handleRowKeyDown(e, () => onSelectConversation?.(convId))}
                >
                  <MessageSquare size={15} className="sidebar-item-icon" />
                  <div className="sidebar-item-content">
                    <span className="sidebar-item-title" title={conv.title || 'New conversation'}>
                      {conv.title || 'New conversation'}
                    </span>
                    {timestamp && <span className="sidebar-item-meta">{timestamp}</span>}
                  </div>
                  <button
                    type="button"
                    className="sidebar-delete-btn"
                    title="Delete conversation"
                    aria-label={`Delete conversation ${conv.title || 'thread'}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteConversation?.(convId);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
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
            documents.map((doc) => {
              const isSelected = selectedScope === doc.document_id;
              const isCompleted = doc.status === 'completed' || doc.status === 'ready';
              const isProcessing = doc.status === 'processing' || doc.status === 'queued';
              const isFailed = doc.status === 'failed';
              const progressPct = getProgressPercent(doc.processed_pages, doc.page_count);

              return (
                <div
                  key={doc.document_id}
                  role="button"
                  tabIndex={0}
                  aria-pressed={isSelected}
                  className={`sidebar-item document-item ${isSelected ? 'active' : ''} ${isFailed ? 'failed' : ''}`}
                  onClick={() => onSelectScope?.(doc.document_id)}
                  onKeyDown={(e) => handleRowKeyDown(e, () => onSelectScope?.(doc.document_id))}
                >
                  {isProcessing ? (
                    <Loader2 size={15} className="sidebar-item-icon spinner" />
                  ) : isFailed ? (
                    <AlertCircle size={15} className="sidebar-item-icon error-icon" />
                  ) : isCompleted ? (
                    <CheckCircle2 size={15} className="sidebar-item-icon success-icon" />
                  ) : (
                    <FileText size={15} className="sidebar-item-icon" />
                  )}

                  <div className="sidebar-item-content">
                    <span className="sidebar-item-title" title={doc.file_name}>
                      {doc.file_name || 'Untitled.pdf'}
                    </span>

                    {isCompleted && (
                      <span className="sidebar-item-meta">
                        {doc.page_count ?? 0} page{doc.page_count === 1 ? '' : 's'} •{' '}
                        {doc.chunk_count ?? 0} chunk{doc.chunk_count === 1 ? '' : 's'}
                      </span>
                    )}

                    {isProcessing && (
                      <div className="doc-progress">
                        <div
                          className="doc-progress-bar"
                          role="progressbar"
                          aria-valuenow={progressPct}
                          aria-valuemin={0}
                          aria-valuemax={100}
                        >
                          <div
                            className="doc-progress-fill"
                            style={{ width: `${progressPct}%` }}
                          />
                        </div>
                        <span className="sidebar-item-meta">
                          {doc.page_count > 0
                            ? `${doc.processed_pages || 0}/${doc.page_count} pages (${progressPct}%)`
                            : doc.status === 'queued'
                              ? 'Queued...'
                              : 'Processing...'}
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
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteDocument?.(doc.document_id);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </section>
    </aside>
  );
}
