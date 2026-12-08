"use client";

import React, { useState } from "react";
import {
  FileText,
  Trash2,
  Layers,
  Cpu,
  Search,
  CheckCircle2,
  Clock,
  AlertTriangle,
  RefreshCw,
} from "lucide-react";
import { DocumentMetadata } from "@/types/api";
import { formatBytes, formatDate } from "@/lib/utils";
import { apiClient } from "@/lib/api";

interface DocumentTableProps {
  documents: DocumentMetadata[];
  indexedFilenames: Set<string>;
  isLoading: boolean;
  onRefresh: () => void;
}

export function DocumentTable({
  documents,
  indexedFilenames,
  isLoading,
  onRefresh,
}: DocumentTableProps) {
  const [searchFilter, setSearchFilter] = useState("");
  const [actionInProgress, setActionInProgress] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<{
    text: string;
    type: "success" | "error";
  } | null>(null);
  const [deleteConfirmDoc, setDeleteConfirmDoc] = useState<string | null>(null);

  const filteredDocs = documents.filter((doc) =>
    doc.filename.toLowerCase().includes(searchFilter.toLowerCase().trim())
  );

  const handleIndex = async (filename: string) => {
    setActionInProgress(filename);
    setActionMessage(null);
    try {
      const res = await apiClient.indexDocument(filename);
      setActionMessage({
        text: `Indexed "${filename}" (${res.total_chunks} chunks).`,
        type: "success",
      });
      onRefresh();
    } catch (err: unknown) {
      setActionMessage({
        text: err instanceof Error ? err.message : `Failed to index ${filename}`,
        type: "error",
      });
    } finally {
      setActionInProgress(null);
    }
  };

  const handleProcess = async (filename: string) => {
    setActionInProgress(filename);
    setActionMessage(null);
    try {
      const res = await apiClient.processDocument(filename);
      setActionMessage({
        text: `Processed "${filename}": ${res.total_chunks} chunks, ${res.total_pages} pages.`,
        type: "success",
      });
    } catch (err: unknown) {
      setActionMessage({
        text: err instanceof Error ? err.message : `Failed to process ${filename}`,
        type: "error",
      });
    } finally {
      setActionInProgress(null);
    }
  };

  const handleDelete = async (filename: string) => {
    setActionInProgress(filename);
    setActionMessage(null);
    try {
      await apiClient.deleteDocument(filename);
      setActionMessage({
        text: `Document "${filename}" deleted successfully.`,
        type: "success",
      });
      setDeleteConfirmDoc(null);
      onRefresh();
    } catch (err: unknown) {
      setActionMessage({
        text: err instanceof Error ? err.message : `Failed to delete ${filename}`,
        type: "error",
      });
    } finally {
      setActionInProgress(null);
    }
  };

  return (
    <div className="space-y-4">
      {/* Toast Alert Message */}
      {actionMessage && (
        <div
          className={`p-3 rounded-xl border text-xs flex items-center justify-between ${
            actionMessage.type === "success"
              ? "bg-emerald-950/40 border-emerald-500/30 text-emerald-300"
              : "bg-red-950/40 border-red-500/30 text-red-300"
          }`}
        >
          <span>{actionMessage.text}</span>
          <button
            type="button"
            onClick={() => setActionMessage(null)}
            aria-label="Dismiss message"
            className="text-slate-400 hover:text-white ml-2"
          >
            ×
          </button>
        </div>
      )}

      {/* Search and Table Controls */}
      <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={searchFilter}
            onChange={(e) => setSearchFilter(e.target.value)}
            placeholder="Filter documents by filename..."
            className="w-full bg-[#0d1527] border border-[#1e2f52] focus:border-blue-500 rounded-lg pl-10 pr-4 py-2 text-xs text-slate-100 placeholder-slate-500 outline-none transition-colors"
          />
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span>
            Showing <strong className="text-slate-200">{filteredDocs.length}</strong> of{" "}
            {documents.length} papers
          </span>
        </div>
      </div>

      {/* Main Documents Table Card */}
      <div className="bg-[#0d1527] border border-[#1e2f52] rounded-xl overflow-hidden glow-card">
        {isLoading ? (
          <div className="py-16 text-center text-slate-400 text-xs">
            <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-2" />
            Loading research documents...
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="py-16 text-center">
            <FileText className="w-10 h-10 text-slate-500 mx-auto mb-3" />
            <h3 className="text-sm font-semibold text-slate-200">
              {searchFilter ? "No matching documents" : "Document Library is Empty"}
            </h3>
            <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
              {searchFilter
                ? `No documents match "${searchFilter}". Try adjusting your search query.`
                : "Upload PDF research papers to start building your semantic knowledge base."}
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#0a0f1d] border-b border-[#15203b] text-slate-400 font-semibold uppercase tracking-wider text-[10px]">
                <tr>
                  <th className="py-3 px-4">Document</th>
                  <th className="py-3 px-4">Pages</th>
                  <th className="py-3 px-4">Size</th>
                  <th className="py-3 px-4">Uploaded</th>
                  <th className="py-3 px-4">Status</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#15203b]">
                {filteredDocs.map((doc) => {
                  const isIndexed = indexedFilenames.has(doc.filename);
                  const isBusy = actionInProgress === doc.filename;

                  return (
                    <tr
                      key={doc.filename}
                      className="hover:bg-[#111c34]/50 transition-colors group"
                    >
                      {/* Document Name */}
                      <td className="py-3.5 px-4">
                        <div className="flex items-center gap-3">
                          <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center shrink-0 text-blue-400">
                            <FileText className="w-4 h-4" />
                          </div>
                          <span
                            className="font-medium text-slate-200 truncate max-w-xs sm:max-w-md block"
                            title={doc.filename}
                          >
                            {doc.filename}
                          </span>
                        </div>
                      </td>

                      {/* Pages */}
                      <td className="py-3.5 px-4 font-mono text-slate-300">
                        {doc.page_count}
                      </td>

                      {/* File Size */}
                      <td className="py-3.5 px-4 text-slate-400">
                        {formatBytes(doc.size_bytes)}
                      </td>

                      {/* Upload Date */}
                      <td className="py-3.5 px-4 text-slate-400 whitespace-nowrap">
                        {formatDate(doc.uploaded_at)}
                      </td>

                      {/* Status Badge */}
                      <td className="py-3.5 px-4">
                        {isIndexed ? (
                          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                            <CheckCircle2 className="w-3 h-3" />
                            Indexed in FAISS
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
                            <Clock className="w-3 h-3" />
                            Not Indexed
                          </span>
                        )}
                      </td>

                      {/* Actions */}
                      <td className="py-3.5 px-4 text-right">
                        <div className="flex items-center justify-end gap-1.5">
                          {!isIndexed && (
                            <button
                              onClick={() => handleIndex(doc.filename)}
                              disabled={isBusy}
                              className="px-2.5 py-1 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 text-blue-400 border border-blue-500/30 font-medium text-[11px] transition-colors disabled:opacity-50 flex items-center gap-1"
                              title="Generate embeddings and add to vector store"
                            >
                              {isBusy ? (
                                <RefreshCw className="w-3 h-3 animate-spin" />
                              ) : (
                                <Layers className="w-3 h-3" />
                              )}
                              Index
                            </button>
                          )}

                          <button
                            onClick={() => handleProcess(doc.filename)}
                            disabled={isBusy}
                            className="px-2.5 py-1 rounded-lg bg-[#111c34] hover:bg-[#162445] text-slate-300 border border-[#1e2f52] font-medium text-[11px] transition-colors disabled:opacity-50 flex items-center gap-1"
                            title="Extract text and test chunking"
                          >
                            <Cpu className="w-3 h-3 text-slate-400" />
                            Chunk
                          </button>

                          <button
                            type="button"
                            onClick={() => setDeleteConfirmDoc(doc.filename)}
                            disabled={isBusy}
                            aria-label={`Delete ${doc.filename}`}
                            className="p-1.5 rounded-lg bg-red-950/20 hover:bg-red-900/30 text-red-400 border border-red-500/20 transition-colors disabled:opacity-50"
                            title="Delete document"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Delete Confirmation Modal */}
      {deleteConfirmDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
          <div className="bg-[#0a0f1d] border border-red-500/30 rounded-2xl p-5 max-w-md w-full shadow-2xl glow-card space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-red-500/10 border border-red-500/20 text-red-400 flex items-center justify-center shrink-0">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-slate-100">
                  Delete Document
                </h4>
                <p className="text-xs text-slate-400">
                  This will remove the file from storage and evict all chunks from the vector index.
                </p>
              </div>
            </div>

            <div className="p-3 bg-[#0d1527] border border-[#1e2f52] rounded-lg">
              <p className="text-xs font-mono text-slate-200 truncate">
                {deleteConfirmDoc}
              </p>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                onClick={() => setDeleteConfirmDoc(null)}
                className="px-3.5 py-1.5 rounded-lg bg-[#111c34] hover:bg-[#152342] text-slate-300 border border-[#1e2f52] text-xs font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={() => handleDelete(deleteConfirmDoc)}
                disabled={actionInProgress === deleteConfirmDoc}
                className="px-3.5 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-medium transition-colors disabled:opacity-50 flex items-center gap-1.5"
              >
                {actionInProgress === deleteConfirmDoc && (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                )}
                Confirm Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

