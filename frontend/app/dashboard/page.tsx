"use client";

import React, { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import {
  FileText,
  Layers,
  Database,
  Sparkles,
  UploadCloud,
  MessageSquare,
  AlertCircle,
  RefreshCw,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { StatCard } from "@/components/dashboard/StatCard";
import { RecentDocuments } from "@/components/dashboard/RecentDocuments";
import { QuickActions } from "@/components/dashboard/QuickActions";
import { apiClient } from "@/lib/api";
import { DocumentMetadata, IndexStatusResponse } from "@/types/api";

export default function DashboardPage() {
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchData = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const [docsRes, statusRes] = await Promise.allSettled([
        apiClient.listDocuments(),
        apiClient.getIndexStatus(),
      ]);

      if (docsRes.status === "fulfilled") {
        setDocuments(docsRes.value.documents || []);
      } else {
        console.warn("Could not load documents:", docsRes.reason);
      }

      if (statusRes.status === "fulfilled") {
        setIndexStatus(statusRes.value);
      } else {
        console.warn("Could not load vector status:", statusRes.reason);
      }

      if (docsRes.status === "rejected" || statusRes.status === "rejected") {
        const failedReason =
          docsRes.status === "rejected"
            ? docsRes.reason
            : statusRes.status === "rejected"
            ? statusRes.reason
            : null;
        setError(
          failedReason?.message || "Failed to communicate with FastAPI backend."
        );
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Unexpected error";
      setError(msg);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const indexedFilenames = new Set(indexStatus?.indexed_documents || []);

  const totalIndexedCount = indexStatus?.total_documents ?? 0;
  const totalChunksCount = indexStatus?.total_chunks ?? 0;

  return (
    <AppShell
      title="Research Dashboard"
      subtitle="Overview of indexed research literature and vector store status"
      actions={
        <div className="flex items-center gap-2">
          <button
            onClick={fetchData}
            disabled={isLoading}
            className="p-2 rounded-lg bg-[#0d1527] border border-[#1e2f52] text-slate-300 hover:text-white hover:border-[#2d4575] transition-colors disabled:opacity-50"
            title="Refresh dashboard data"
          >
            <RefreshCw
              className={`w-4 h-4 ${isLoading ? "animate-spin text-blue-400" : ""}`}
            />
          </button>
          <Link
            href="/upload"
            className="flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white shadow-sm shadow-blue-500/20 transition-colors"
          >
            <UploadCloud className="w-3.5 h-3.5" />
            Upload PDF
          </Link>
        </div>
      }
    >
      {/* Welcome Banner */}
      <div className="relative overflow-hidden rounded-2xl bg-gradient-to-r from-blue-950/60 via-[#0d1527] to-[#0a0f1d] border border-blue-500/20 p-6 glow-accent">
        <div className="relative z-10 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-blue-500/10 border border-blue-500/20 text-[11px] font-medium text-blue-400 mb-3">
            <Sparkles className="w-3 h-3" />
            Grounded RAG Research Engine
          </div>
          <h2 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            Research Assistant Workspace
          </h2>
          <p className="mt-1.5 text-xs sm:text-sm text-slate-300 leading-relaxed">
            Upload scientific papers, extract and chunk text with PyMuPDF, index dense 384-d embeddings in FAISS, and query your knowledge base using local Qwen3 4B inference with strict source attribution.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <Link
              href="/chat"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-all shadow-md shadow-blue-600/20"
            >
              <MessageSquare className="w-3.5 h-3.5" />
              Ask AI Research Chat
            </Link>
            <Link
              href="/documents"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#111c34] hover:bg-[#152342] border border-[#1e2f52] text-xs font-semibold text-slate-200 transition-colors"
            >
              <FileText className="w-3.5 h-3.5 text-blue-400" />
              Browse Documents
            </Link>
          </div>
        </div>
      </div>

      {/* Backend connection warning if any */}
      {error && (
        <div className="p-4 rounded-xl bg-red-950/30 border border-red-500/30 flex items-start gap-3 text-red-200 text-xs">
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div className="flex-1">
            <p className="font-semibold text-red-300">Backend Connectivity Notice</p>
            <p className="mt-0.5 text-red-400/90">{error}</p>
            <p className="mt-1 text-[11px] text-slate-400">
              Run <code className="text-slate-300 font-mono">uvicorn backend.main:app --reload</code> to start the FastAPI server on port 8000.
            </p>
          </div>
          <button
            onClick={fetchData}
            className="px-2.5 py-1 rounded bg-red-900/40 hover:bg-red-800/40 border border-red-700/50 text-[11px] text-red-200 transition-colors"
          >
            Retry
          </button>
        </div>
      )}

      {/* Stats Cards Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Uploaded Documents"
          value={isLoading ? "—" : documents.length}
          subtitle={
            documents.length === 1
              ? "1 PDF in storage"
              : `${documents.length} PDFs in storage`
          }
          icon={FileText}
          badge={documents.length > 0 ? "Active" : "Empty"}
          badgeType={documents.length > 0 ? "success" : "warning"}
        />

        <StatCard
          title="Indexed in FAISS"
          value={isLoading ? "—" : totalIndexedCount}
          subtitle={`${totalIndexedCount} of ${documents.length} indexed`}
          icon={Layers}
          badge="Vectorized"
          badgeType={totalIndexedCount > 0 ? "success" : "default"}
        />

        <StatCard
          title="Extracted Text Chunks"
          value={isLoading ? "—" : totalChunksCount}
          subtitle="Semantic passages ready"
          icon={Database}
          badge="384-d"
          badgeType="default"
        />

        <StatCard
          title="Inference Model"
          value="Qwen3 4B"
          subtitle="Local Ollama Inference"
          icon={Sparkles}
          badge="Grounded"
          badgeType="success"
        />
      </div>

      {/* Main Grid: Recent Documents & Quick Actions */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <RecentDocuments
            documents={documents}
            indexedFilenames={indexedFilenames}
            isLoading={isLoading}
          />
        </div>
        <div className="lg:col-span-1">
          <QuickActions indexStatus={indexStatus} />
        </div>
      </div>
    </AppShell>
  );
}

