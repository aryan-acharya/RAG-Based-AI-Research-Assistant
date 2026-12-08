"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  UploadCloud,
  FileText,
  CheckCircle2,
  AlertCircle,
  AlertTriangle,
  MessageSquare,
  Info,
  X,
  RefreshCw,
  Layers,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { Dropzone } from "@/components/upload/Dropzone";
import { apiClient, ApiClientError } from "@/lib/api";
import { DocumentMetadata } from "@/types/api";
import { formatBytes } from "@/lib/utils";

type PipelineStage =
  | "idle"
  | "uploading"
  | "uploaded"
  | "indexing"
  | "indexed"
  | "index_failed";

export default function UploadPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [autoIndex, setAutoIndex] = useState(true);
  const [stage, setStage] = useState<PipelineStage>("idle");
  const [uploadedDoc, setUploadedDoc] = useState<DocumentMetadata | null>(null);
  const [indexedResult, setIndexedResult] = useState<{
    chunks: number;
    dimension: number;
  } | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);

  const isBusy = stage === "uploading" || stage === "indexing";

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setStage("idle");
    setUploadedDoc(null);
    setIndexedResult(null);
    setUploadError(null);
    setIndexError(null);
  };

  const runIndexing = async (filename: string) => {
    setStage("indexing");
    setIndexError(null);
    try {
      const indexRes = await apiClient.indexDocument(filename);
      setIndexedResult({
        chunks: indexRes.total_chunks,
        dimension: indexRes.embedding_dimension,
      });
      setStage("indexed");
    } catch (err: unknown) {
      if (err instanceof ApiClientError && err.status === 409) {
        // Already indexed in FAISS
        const status = await apiClient.getIndexStatus().catch(() => null);
        const existingChunks = status?.document_chunk_counts?.[filename] ?? 0;
        setIndexedResult({
          chunks: existingChunks,
          dimension: status?.embedding_dimension ?? 384,
        });
        setStage("indexed");
        return;
      }

      const msg =
        err instanceof Error
          ? err.message
          : "Failed to extract text and index PDF in FAISS.";
      setIndexError(msg);
      setStage("index_failed");
    }
  };

  const handleUpload = async () => {
    if (!selectedFile || isBusy) return;

    setStage("uploading");
    setUploadError(null);
    setIndexError(null);
    setUploadedDoc(null);
    setIndexedResult(null);

    try {
      const uploadRes = await apiClient.uploadDocument(selectedFile);
      setUploadedDoc(uploadRes.document);
      setSelectedFile(null);

      if (autoIndex) {
        await runIndexing(uploadRes.document.filename);
      } else {
        setStage("uploaded");
      }
    } catch (err: unknown) {
      const msg =
        err instanceof ApiClientError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Document upload failed.";
      setUploadError(msg);
      setStage("idle");
    }
  };

  const handleRetryIndex = async () => {
    if (!uploadedDoc || isBusy) return;
    await runIndexing(uploadedDoc.filename);
  };

  return (
    <AppShell
      title="Upload Research PDF"
      subtitle="Add academic papers to your local research knowledge base"
    >
      <div className="max-w-3xl mx-auto space-y-6">
        {/* Upload Dropzone */}
        <Dropzone onFileSelect={handleFileSelect} disabled={isBusy} />

        {/* Selected File Stage & Actions */}
        {selectedFile && (
          <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-5 glow-card space-y-4">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3 min-w-0">
                <div className="w-10 h-10 rounded-xl bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center shrink-0">
                  <FileText className="w-5 h-5" />
                </div>
                <div className="min-w-0">
                  <h4 className="text-sm font-semibold text-slate-100 truncate">
                    {selectedFile.name}
                  </h4>
                  <p className="text-xs text-slate-400">
                    {formatBytes(selectedFile.size)} • Ready to upload
                  </p>
                </div>
              </div>

              {!isBusy && (
                <button
                  type="button"
                  onClick={() => setSelectedFile(null)}
                  aria-label="Remove selected file"
                  className="p-1.5 rounded-lg bg-[#111c34] text-slate-400 hover:text-white border border-[#1e2f52]"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>

            {/* Auto-Index Option */}
            <div className="pt-2 border-t border-[#15203b] flex items-center justify-between gap-2">
              <label className="flex items-center gap-2.5 cursor-pointer text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={autoIndex}
                  onChange={(e) => setAutoIndex(e.target.checked)}
                  disabled={isBusy}
                  className="w-4 h-4 rounded bg-[#111c34] border-[#1e2f52] text-blue-600 focus:ring-blue-500"
                />
                <span>
                  Automatically extract text, embed, and index in FAISS after upload
                </span>
              </label>
              <span className="text-[10px] text-blue-400 bg-blue-500/10 border border-blue-500/20 px-2 py-0.5 rounded-full font-mono shrink-0">
                384-d
              </span>
            </div>

            {/* Separate Upload & Indexing Progress Steps */}
            {isBusy && (
              <div className="p-3.5 rounded-xl bg-[#0a0f1d] border border-[#1e2f52] space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-2 text-slate-200 font-medium">
                    <div className="w-3.5 h-3.5 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
                    {stage === "uploading"
                      ? "Step 1/2: Uploading and validating PDF..."
                      : "Step 2/2: Extracting text, chunking, and indexing in FAISS..."}
                  </span>
                  <span className="font-mono text-[11px] text-blue-400">
                    {stage === "uploading" ? "Uploading" : "Indexing"}
                  </span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-[#111c34] overflow-hidden">
                  <div
                    className={`h-full bg-blue-500 transition-all duration-300 ${
                      stage === "uploading" ? "w-1/2 animate-pulse" : "w-5/6 animate-pulse"
                    }`}
                  />
                </div>
              </div>
            )}

            {/* Upload Button */}
            <div className="pt-1 flex justify-end">
              <button
                type="button"
                onClick={handleUpload}
                disabled={isBusy}
                className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs sm:text-sm font-semibold text-white shadow-md shadow-blue-500/20 transition-all flex items-center justify-center gap-2 disabled:opacity-50"
              >
                {isBusy ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                    <span>
                      {stage === "uploading" ? "Uploading PDF..." : "Indexing in FAISS..."}
                    </span>
                  </>
                ) : (
                  <>
                    <UploadCloud className="w-4 h-4" />
                    <span>{autoIndex ? "Upload & Index Paper" : "Upload Paper"}</span>
                  </>
                )}
              </button>
            </div>
          </div>
        )}

        {/* Standalone Indexing Progress (for retries after upload) */}
        {!selectedFile && stage === "indexing" && uploadedDoc && (
          <div className="bg-[#0d1527] border border-blue-500/30 rounded-2xl p-5 glow-card space-y-3 text-xs">
            <div className="flex items-center gap-2.5 text-blue-300 font-semibold">
              <div className="w-4 h-4 border-2 border-blue-400 border-t-transparent rounded-full animate-spin" />
              <span>Indexing &ldquo;{uploadedDoc.filename}&rdquo; in FAISS vector store...</span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-[#111c34] overflow-hidden">
              <div className="h-full w-3/4 bg-blue-500 animate-pulse" />
            </div>
          </div>
        )}

        {/* Upload + Indexing Result Card */}
        {uploadedDoc && stage !== "indexing" && (
          <div
            className={`bg-[#0d1527] border rounded-2xl p-5 glow-card space-y-4 ${
              stage === "indexed"
                ? "border-emerald-500/30"
                : "border-amber-500/30"
            }`}
          >
            <div className="flex items-center gap-3">
              <div
                className={`w-10 h-10 rounded-xl border flex items-center justify-center shrink-0 ${
                  stage === "indexed"
                    ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
                    : "bg-amber-500/10 border-amber-500/20 text-amber-400"
                }`}
              >
                {stage === "indexed" ? (
                  <CheckCircle2 className="w-6 h-6" />
                ) : (
                  <AlertTriangle className="w-6 h-6" />
                )}
              </div>
              <div className="min-w-0">
                <h4
                  className={`text-sm font-semibold ${
                    stage === "indexed" ? "text-emerald-300" : "text-amber-300"
                  }`}
                >
                  {stage === "indexed"
                    ? "Document Uploaded & Indexed"
                    : stage === "index_failed"
                    ? "Uploaded Successfully — Indexing Failed"
                    : "Document Stored (Not Yet Indexed)"}
                </h4>
                <p className="text-xs text-slate-300 break-words">
                  {stage === "indexed"
                    ? `${uploadedDoc.filename} is indexed in FAISS and ready for Research Chat.`
                    : `${uploadedDoc.filename} is saved in storage, but must be indexed before it can be queried in Research Chat.`}
                </p>
              </div>
            </div>

            {indexError && (
              <div
                role="alert"
                className="p-3 rounded-xl bg-red-950/40 border border-red-500/30 text-xs text-red-200 flex items-start gap-2.5"
              >
                <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold text-red-300">Indexing Error</p>
                  <p className="text-red-300/90 break-words">{indexError}</p>
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs bg-[#070b14]/60 p-3 rounded-xl border border-[#15203b]">
              <div>
                <span className="text-slate-400 text-[11px]">Pages</span>
                <p className="font-semibold text-slate-200 mt-0.5 font-mono">
                  {uploadedDoc.page_count}
                </p>
              </div>
              <div>
                <span className="text-slate-400 text-[11px]">File Size</span>
                <p className="font-semibold text-slate-200 mt-0.5">
                  {formatBytes(uploadedDoc.size_bytes)}
                </p>
              </div>
              <div>
                <span className="text-slate-400 text-[11px]">FAISS Status</span>
                <p
                  className={`font-semibold mt-0.5 ${
                    stage === "indexed" ? "text-emerald-400" : "text-amber-400"
                  }`}
                >
                  {stage === "indexed" ? "Indexed" : "Not Indexed"}
                </p>
              </div>
              <div>
                <span className="text-slate-400 text-[11px]">Text Chunks</span>
                <p className="font-semibold text-slate-200 mt-0.5 font-mono">
                  {indexedResult ? indexedResult.chunks : "0"}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap gap-3 pt-1">
              {stage !== "indexed" && (
                <button
                  type="button"
                  onClick={handleRetryIndex}
                  disabled={isBusy}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors disabled:opacity-50"
                >
                  {stage === "index_failed" ? (
                    <>
                      <RefreshCw className="w-3.5 h-3.5" />
                      Retry Indexing
                    </>
                  ) : (
                    <>
                      <Layers className="w-3.5 h-3.5" />
                      Index in FAISS Now
                    </>
                  )}
                </button>
              )}

              {stage === "indexed" && (
                <Link
                  href="/chat"
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors"
                >
                  <MessageSquare className="w-3.5 h-3.5" />
                  Query in Research Chat
                </Link>
              )}

              <Link
                href="/documents"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#111c34] hover:bg-[#152342] text-xs font-semibold text-slate-200 border border-[#1e2f52] transition-colors"
              >
                <FileText className="w-3.5 h-3.5 text-blue-400" />
                View Library
              </Link>
            </div>
          </div>
        )}

        {/* Upload Failure Notification */}
        {uploadError && (
          <div
            role="alert"
            className="p-4 rounded-xl bg-red-950/40 border border-red-500/30 text-red-200 text-xs flex items-start gap-3"
          >
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <div className="min-w-0 flex-1">
              <p className="font-semibold text-red-300">Upload Failed</p>
              <p className="mt-0.5 text-red-300/90 break-words">{uploadError}</p>
            </div>
          </div>
        )}

        {/* Informational Guidance Card */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-xl p-5 text-xs space-y-3">
          <div className="flex items-center gap-2 text-slate-200 font-semibold">
            <Info className="w-4 h-4 text-blue-400" />
            <span>Guidelines for Best Research Results</span>
          </div>

          <ul className="space-y-1.5 text-slate-400 list-disc list-inside">
            <li>
              <strong className="text-slate-300">Digital / Text-based PDFs:</strong> Scanned image-only PDFs without OCR cannot yield extractable text and will be rejected during indexing.
            </li>
            <li>
              <strong className="text-slate-300">Chunking &amp; Lineage:</strong> Documents are sliced into 500-character overlapping chunks (100-character overlap) while preserving 1-based page numbers.
            </li>
            <li>
              <strong className="text-slate-300">Strict Anti-Fabrication:</strong> All answers generated in chat cite genuine passage chunks verified by the backend.
            </li>
          </ul>
        </div>
      </div>
    </AppShell>
  );
}
