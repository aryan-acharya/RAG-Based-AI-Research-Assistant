"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  UploadCloud,
  FileText,
  CheckCircle2,
  AlertCircle,
  MessageSquare,
  Info,
  X,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { Dropzone } from "@/components/upload/Dropzone";
import { apiClient } from "@/lib/api";
import { DocumentMetadata } from "@/types/api";
import { formatBytes } from "@/lib/utils";

export default function UploadPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [autoIndex, setAutoIndex] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [statusStep, setStatusStep] = useState<string | null>(null);
  const [uploadedDoc, setUploadedDoc] = useState<DocumentMetadata | null>(null);
  const [indexedResult, setIndexedResult] = useState<{
    chunks: number;
    dimension: number;
  } | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setUploadedDoc(null);
    setIndexedResult(null);
    setErrorMessage(null);
  };

  const handleUpload = async () => {
    if (!selectedFile) return;

    setIsUploading(true);
    setErrorMessage(null);
    setStatusStep("Uploading document to backend...");

    try {
      // Step 1: Upload PDF to backend
      const uploadRes = await apiClient.uploadDocument(selectedFile);
      setUploadedDoc(uploadRes.document);

      // Step 2: Auto-index if checked
      if (autoIndex) {
        setStatusStep("Extracting text and generating FAISS vector index...");
        try {
          const indexRes = await apiClient.indexDocument(uploadRes.document.filename);
          setIndexedResult({
            chunks: indexRes.total_chunks,
            dimension: indexRes.embedding_dimension,
          });
        } catch (idxErr: unknown) {
          // If indexing fails after upload, show warning but preserve upload success
          console.warn("Indexing failed after upload:", idxErr);
          setErrorMessage(
            `Document uploaded successfully, but automatic FAISS indexing failed: ${
              idxErr instanceof Error ? idxErr.message : "Unknown error"
            }`
          );
        }
      }

      setStatusStep(null);
      setSelectedFile(null);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof Error ? err.message : "Document upload failed."
      );
      setStatusStep(null);
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <AppShell
      title="Upload Research PDF"
      subtitle="Add academic papers to your local research knowledge base"
    >
      <div className="max-w-3xl mx-auto space-y-6">
        {/* Upload Dropzone */}
        <Dropzone onFileSelect={handleFileSelect} disabled={isUploading} />

        {/* Selected File Stage & Actions */}
        {selectedFile && (
          <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-5 glow-card space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center shrink-0">
                  <FileText className="w-5 h-5" />
                </div>
                <div>
                  <h4 className="text-sm font-semibold text-slate-100 truncate max-w-sm sm:max-w-md">
                    {selectedFile.name}
                  </h4>
                  <p className="text-xs text-slate-400">
                    {formatBytes(selectedFile.size)} • Ready to upload
                  </p>
                </div>
              </div>

              {!isUploading && (
                <button
                  onClick={() => setSelectedFile(null)}
                  className="p-1.5 rounded-lg bg-[#111c34] text-slate-400 hover:text-white border border-[#1e2f52]"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>

            {/* Auto-Index Option */}
            <div className="pt-2 border-t border-[#15203b] flex items-center justify-between">
              <label className="flex items-center gap-2.5 cursor-pointer text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={autoIndex}
                  onChange={(e) => setAutoIndex(e.target.checked)}
                  disabled={isUploading}
                  className="w-4 h-4 rounded bg-[#111c34] border-[#1e2f52] text-blue-600 focus:ring-0 focus:ring-offset-0"
                />
                <span>
                  Automatically vectorize & index in FAISS after upload
                </span>
              </label>
              <span className="text-[10px] text-blue-400 bg-blue-500/10 border border-blue-500/20 px-2 py-0.5 rounded-full font-mono">
                384-d
              </span>
            </div>

            {/* Upload Button */}
            <div className="pt-2 flex justify-end">
              <button
                onClick={handleUpload}
                disabled={isUploading}
                className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs sm:text-sm font-semibold text-white shadow-md shadow-blue-500/20 transition-all flex items-center justify-center gap-2 disabled:opacity-50"
              >
                {isUploading ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                    <span>{statusStep || "Processing..."}</span>
                  </>
                ) : (
                  <>
                    <UploadCloud className="w-4 h-4" />
                    <span>Upload & Process Paper</span>
                  </>
                )}
              </button>
            </div>
          </div>
        )}

        {/* Upload Success Card */}
        {uploadedDoc && (
          <div className="bg-[#0d1527] border border-emerald-500/30 rounded-2xl p-5 glow-card space-y-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 flex items-center justify-center shrink-0">
                <CheckCircle2 className="w-6 h-6" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-emerald-300">
                  Document Uploaded Successfully
                </h4>
                <p className="text-xs text-slate-300">
                  {uploadedDoc.filename} has been saved to your research library.
                </p>
              </div>
            </div>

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
                <p className="font-semibold text-emerald-400 mt-0.5">
                  {indexedResult ? "Indexed" : "Stored"}
                </p>
              </div>
              <div>
                <span className="text-slate-400 text-[11px]">Text Chunks</span>
                <p className="font-semibold text-slate-200 mt-0.5 font-mono">
                  {indexedResult ? indexedResult.chunks : "Pending"}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap gap-3 pt-2">
              <Link
                href="/chat"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors"
              >
                <MessageSquare className="w-3.5 h-3.5" />
                Query in Research Chat
              </Link>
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

        {/* Error Notification */}
        {errorMessage && (
          <div className="p-4 rounded-xl bg-red-950/40 border border-red-500/30 text-red-200 text-xs flex items-start gap-3">
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-red-300">Upload Issue</p>
              <p className="mt-0.5 text-red-400/90">{errorMessage}</p>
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
              <strong className="text-slate-300">Digital / Text-based PDFs:</strong> Scanned image-only PDFs without OCR cannot yield extractable text.
            </li>
            <li>
              <strong className="text-slate-300">Chunking & Lineage:</strong> Documents are automatically sliced into 1,000-character overlapping chunks while preserving 1-based page numbers.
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

