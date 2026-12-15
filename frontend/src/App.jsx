import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BookOpen, Menu, X } from 'lucide-react';
import Sidebar from './components/Sidebar';
import ChatSection from './components/ChatSection';
import PdfViewer from './components/PdfViewer';
import {
  checkHealth,
  uploadPdfAsync,
  listDocuments,
  getDocumentStatus,
  deleteDocument,
  listConversations,
  getConversation,
  deleteConversation,
} from './api';

export default function App() {
  const [backendStatus, setBackendStatus] = useState('checking');
  const [documents, setDocuments] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [selectedScope, setSelectedScope] = useState('all');
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [workspaceError, setWorkspaceError] = useState(null);
  const [viewerState, setViewerState] = useState(null);
  const [jumpKey, setJumpKey] = useState(0);
  const [streamResetToken, setStreamResetToken] = useState(0);
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);

  const selectConvSeqRef = useRef(0);

  const refreshDocuments = useCallback(async () => {
    try {
      const docs = await listDocuments();
      setDocuments(Array.isArray(docs) ? docs : []);
    } catch (err) {
      setWorkspaceError(err?.message || 'Failed to load documents.');
    }
  }, []);

  const refreshConversations = useCallback(async () => {
    try {
      const convs = await listConversations();
      setConversations(Array.isArray(convs) ? convs : []);
    } catch (err) {
      setWorkspaceError(err?.message || 'Failed to load conversations.');
    }
  }, []);

  // Initial health check + initial data fetch.
  useEffect(() => {
    let cancelled = false;

    async function pingBackend() {
      const res = await checkHealth();
      if (!cancelled) {
        setBackendStatus(res.status === 'healthy' ? 'online' : 'offline');
      }
    }

    async function loadInitialData() {
      try {
        const [docs, convs] = await Promise.all([listDocuments(), listConversations()]);
        if (cancelled) return;
        setDocuments(Array.isArray(docs) ? docs : []);
        setConversations(Array.isArray(convs) ? convs : []);
      } catch (err) {
        if (!cancelled) {
          setWorkspaceError(err?.message || 'Failed to load workspace data.');
        }
      }
    }

    pingBackend();
    loadInitialData();

    const interval = setInterval(pingBackend, 15000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  // Poll document status every 1.5s while any document is queued or processing.
  useEffect(() => {
    const pendingDocs = documents.filter(
      (doc) => doc.status === 'queued' || doc.status === 'processing',
    );
    if (pendingDocs.length === 0) return;

    let cancelled = false;

    const pollStatuses = async () => {
      const results = await Promise.allSettled(
        pendingDocs.map((doc) => getDocumentStatus(doc.document_id)),
      );
      if (cancelled) return;

      let shouldRefreshList = false;
      const updatesById = new Map();

      for (const result of results) {
        if (result.status === 'fulfilled' && result.value) {
          const updated = result.value;
          updatesById.set(updated.document_id, updated);
          if (updated.status === 'completed' || updated.status === 'failed') {
            shouldRefreshList = true;
          }
        }
      }

      if (updatesById.size > 0) {
        setDocuments((prev) =>
          prev.map((doc) => updatesById.get(doc.document_id) || doc),
        );
      }

      if (shouldRefreshList) {
        refreshDocuments();
      }
    };

    const intervalId = setInterval(pollStatuses, 1500);
    return () => {
      cancelled = true;
      clearInterval(intervalId);
    };
  }, [documents, refreshDocuments]);

  const handleUploadFile = async (file) => {
    setWorkspaceError(null);
    setIsUploading(true);
    try {
      const uploaded = await uploadPdfAsync(file);
      await refreshDocuments();
      if (uploaded?.document_id) {
        setSelectedScope(uploaded.document_id);
      }
      setIsMobileSidebarOpen(false);
    } catch (err) {
      setWorkspaceError(err?.message || 'Failed to upload PDF.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDocument = async (docId) => {
    setWorkspaceError(null);
    try {
      await deleteDocument(docId);
      setDocuments((prev) => prev.filter((doc) => doc.document_id !== docId));
      if (selectedScope === docId) {
        setSelectedScope('all');
      }
      if (viewerState?.documentId === docId) {
        setViewerState(null);
      }
    } catch (err) {
      setWorkspaceError(err?.message || 'Failed to delete document.');
    }
  };

  const handleSelectScope = (scope) => {
    setSelectedScope(scope);
    setIsMobileSidebarOpen(false);
  };

  const handleNewChat = () => {
    selectConvSeqRef.current += 1;
    setStreamResetToken((t) => t + 1);
    setActiveConversationId(null);
    setMessages([]);
    setWorkspaceError(null);
    setIsMobileSidebarOpen(false);
  };

  const handleSelectConversation = async (convId) => {
    setWorkspaceError(null);
    setStreamResetToken((t) => t + 1);
    const reqSeq = ++selectConvSeqRef.current;
    try {
      const detail = await getConversation(convId);
      if (reqSeq !== selectConvSeqRef.current) return;
      setActiveConversationId(convId);
      setMessages(Array.isArray(detail?.messages) ? detail.messages : []);

      const scope = detail?.document_scope;
      if (
        scope === 'all' ||
        scope === '__all__' ||
        (typeof scope === 'string' && scope.includes(','))
      ) {
        setSelectedScope('all');
      } else if (
        scope &&
        documents.some((doc) => doc.document_id === scope)
      ) {
        setSelectedScope(scope);
      }
      setIsMobileSidebarOpen(false);
    } catch (err) {
      if (reqSeq !== selectConvSeqRef.current) return;
      setWorkspaceError(err?.message || 'Failed to load conversation.');
    }
  };

  const handleDeleteConversation = async (convId) => {
    setWorkspaceError(null);
    try {
      await deleteConversation(convId);
      setConversations((prev) =>
        prev.filter((conv) => (conv.id ?? conv.conversation_id) !== convId),
      );
      if (activeConversationId === convId) {
        selectConvSeqRef.current += 1;
        setStreamResetToken((t) => t + 1);
        setActiveConversationId(null);
        setMessages([]);
      }
    } catch (err) {
      setWorkspaceError(err?.message || 'Failed to delete conversation.');
    }
  };

  const handleConversationCreated = useCallback(
    (newConvId) => {
      if (newConvId) {
        setActiveConversationId(newConvId);
      }
      refreshConversations();
    },
    [refreshConversations],
  );

  const handleCitationClick = ({ documentId, fileName, page, snippet }) => {
    const resolvedDocId =
      documentId || (selectedScope !== 'all' ? selectedScope : null);
    if (!resolvedDocId) return;

    const matchedDoc = documents.find((d) => d.document_id === resolvedDocId);
    setJumpKey((k) => k + 1);
    setViewerState({
      documentId: resolvedDocId,
      fileName: fileName || matchedDoc?.file_name || 'Document.pdf',
      targetPage: page || 1,
      highlightText: snippet || '',
    });
  };

  const isViewerOpen = Boolean(viewerState?.documentId);

  return (
    <div className="app-shell">
      <header className="header workspace-header">
        <div className="header-left">
          <button
            type="button"
            className="mobile-sidebar-toggle"
            onClick={() => setIsMobileSidebarOpen((prev) => !prev)}
            aria-label={isMobileSidebarOpen ? 'Close sidebar' : 'Open sidebar'}
          >
            {isMobileSidebarOpen ? <X size={18} /> : <Menu size={18} />}
          </button>

          <div className="logo-icon">
            <BookOpen size={22} />
          </div>
          <div>
            <h1 className="app-title">RAG PDF AI</h1>
            <p className="app-subtitle">
              Grounded multi-document Q&A with inline page citations
            </p>
          </div>
        </div>

        <div className="header-right">
          <div className={`status-pill ${backendStatus}`}>
            <span className="status-dot"></span>
            <span>Backend: {backendStatus === 'online' ? 'Connected' : 'Offline'}</span>
          </div>
        </div>
      </header>

      {workspaceError && (
        <div className="workspace-error-banner alert alert-error">
          <span>{workspaceError}</span>
          <button
            type="button"
            className="workspace-error-close"
            onClick={() => setWorkspaceError(null)}
            aria-label="Dismiss error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className={`workspace-grid ${isViewerOpen ? 'with-viewer' : ''}`}>
        <div
          className={`sidebar-drawer ${isMobileSidebarOpen ? 'open' : ''}`}
        >
          <Sidebar
            conversations={conversations}
            activeConversationId={activeConversationId}
            onNewChat={handleNewChat}
            onSelectConversation={handleSelectConversation}
            onDeleteConversation={handleDeleteConversation}
            documents={documents}
            selectedScope={selectedScope}
            onSelectScope={handleSelectScope}
            onDeleteDocument={handleDeleteDocument}
            onUploadFile={handleUploadFile}
            isUploading={isUploading}
          />
        </div>

        <main className="center-pane">
          <ChatSection
            selectedScope={selectedScope}
            documents={documents}
            conversationId={activeConversationId}
            messages={messages}
            streamResetToken={streamResetToken}
            onMessagesChange={setMessages}
            onConversationCreated={handleConversationCreated}
            onCitationClick={handleCitationClick}
          />
        </main>

        {isViewerOpen && (
          <PdfViewer
            documentId={viewerState.documentId}
            fileName={viewerState.fileName}
            targetPage={viewerState.targetPage}
            jumpKey={jumpKey}
            highlightText={viewerState.highlightText}
            onClose={() => setViewerState(null)}
          />
        )}
      </div>
    </div>
  );
}
