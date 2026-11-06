"use client";

import React, { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import {
  UploadCloud,
  Search,
  RefreshCw,
  Layers,
  FileText,
  AlertCircle,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { DocumentTable } from "@/components/documents/DocumentTable";
import { SemanticSearchModal } from "@/components/documents/SemanticSearchModal";
import { apiClient } from "@/lib/api";
import { DocumentMetadata, IndexStatusResponse } from "@/types/api";

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isSearchModalOpen, setIsSearchModalOpen] = useState(false);

  const fetchDocuments = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const [docsRes, statusRes] = await Promise.allSettled([
        apiClient.listDocuments(),
        apiClient.getIndexStatus(),
      ]);

      if (docsRes.status === "fulfilled") {
        setDocuments(docsRes.value.documents || []);
      }
      if (statusRes.status === "fulfilled") {
        setIndexStatus(statusRes.value);
      }

      if (docsRes.status === "rejected" && statusRes.status === "rejected") {
        setError(
          docsRes.reason?.message || "Could not connect to the document API service."
        );
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  const indexedFilenames = new Set(indexStatus?.indexed_documents || []);

  return (
    <AppShell
      title="My Documents"
      subtitle="Manage uploaded research papers, text extraction, and vector index status"
      actions={
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsSearchModalOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] hover:bg-[#111c34] text-xs font-medium text-slate-200 border border-[#1e2f52] transition-colors"
          >
            <Search className="w-3.5 h-3.5 text-blue-400" />
            <span className="hidden sm:inline">Semantic Search</span>
          </button>

          <button
            onClick={fetchDocuments}
            disabled={isLoading}
            className="p-2 rounded-lg bg-[#0d1527] border border-[#1e2f52] text-slate-300 hover:text-white transition-colors disabled:opacity-50"
            title="Refresh documents"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${isLoading ? "animate-spin text-blue-400" : ""}`}
            />
          </button>

          <Link
            href="/upload"
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white shadow-sm shadow-blue-500/20 transition-colors"
          >
            <UploadCloud className="w-3.5 h-3.5" />
            Upload PDF
          </Link>
        </div>
      }
    >
      {/* Diagnostics / Summary Bar */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl bg-[#0d1527] border border-[#1e2f52] flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center">
            <FileText className="w-4 h-4" />
          </div>
          <div>
            <p className="text-xs text-slate-400">Total PDF Papers</p>
            <p className="text-lg font-bold text-slate-100">
              {isLoading ? "—" : documents.length}
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl bg-[#0d1527] border border-[#1e2f52] flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 flex items-center justify-center">
            <Layers className="w-4 h-4" />
          </div>
          <div>
            <p className="text-xs text-slate-400">Indexed in FAISS</p>
            <p className="text-lg font-bold text-slate-100">
              {isLoading ? "—" : indexStatus?.total_documents ?? 0}
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl bg-[#0d1527] border border-[#1e2f52] flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 flex items-center justify-center">
            <Search className="w-4 h-4" />
          </div>
          <div>
            <p className="text-xs text-slate-400">Vector Dimension</p>
            <p className="text-lg font-bold text-slate-100">
              {indexStatus?.embedding_dimension || 384}-d
            </p>
          </div>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-red-950/30 border border-red-500/30 flex items-start gap-3 text-red-300 text-xs">
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Backend Communication Error</p>
            <p className="mt-0.5 text-red-400/90">{error}</p>
          </div>
        </div>
      )}

      {/* Main Document Table */}
      <DocumentTable
        documents={documents}
        indexedFilenames={indexedFilenames}
        isLoading={isLoading}
        onRefresh={fetchDocuments}
      />

      {/* Semantic Search Modal */}
      <SemanticSearchModal
        isOpen={isSearchModalOpen}
        onClose={() => setIsSearchModalOpen(false)}
      />
    </AppShell>
  );
}

