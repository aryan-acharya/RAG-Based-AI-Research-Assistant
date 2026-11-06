import React from "react";
import Link from "next/link";
import { FileText, ArrowRight, UploadCloud, Layers } from "lucide-react";
import { DocumentMetadata } from "@/types/api";
import { formatBytes, formatDate } from "@/lib/utils";

interface RecentDocumentsProps {
  documents: DocumentMetadata[];
  indexedFilenames: Set<string>;
  isLoading: boolean;
}

export function RecentDocuments({
  documents,
  indexedFilenames,
  isLoading,
}: RecentDocumentsProps) {
  const recent = documents.slice(0, 5);

  return (
    <div className="bg-[#0d1527] border border-[#1e2f52] rounded-xl p-5 glow-card">
      <div className="flex items-center justify-between pb-4 border-b border-[#15203b]">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Recent Documents
          </h2>
          <p className="text-xs text-slate-400">
            Recently uploaded research papers in your library
          </p>
        </div>
        <Link
          href="/documents"
          className="text-xs text-blue-400 hover:text-blue-300 flex items-center gap-1 font-medium transition-colors"
        >
          View all ({documents.length})
          <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      </div>

      {isLoading ? (
        <div className="py-10 text-center text-slate-400 text-xs">
          <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-2" />
          Loading documents...
        </div>
      ) : recent.length === 0 ? (
        <div className="py-12 text-center">
          <div className="w-12 h-12 rounded-xl bg-[#111c34] border border-[#1e2f52] flex items-center justify-center mx-auto mb-3 text-slate-400">
            <UploadCloud className="w-6 h-6" />
          </div>
          <h3 className="text-sm font-medium text-slate-200">
            No documents uploaded yet
          </h3>
          <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
            Upload academic PDF papers to extract text, generate embeddings, and query them with AI.
          </p>
          <div className="mt-4">
            <Link
              href="/upload"
              className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-medium text-white transition-colors"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              Upload PDF
            </Link>
          </div>
        </div>
      ) : (
        <div className="divide-y divide-[#15203b]">
          {recent.map((doc) => {
            const isIndexed = indexedFilenames.has(doc.filename);

            return (
              <div
                key={doc.filename}
                className="py-3 flex items-center justify-between gap-4 hover:bg-[#111c34]/40 px-2 rounded-lg transition-colors"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center shrink-0 text-blue-400">
                    <FileText className="w-4 h-4" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-200 truncate">
                      {doc.filename}
                    </p>
                    <p className="text-[11px] text-slate-400">
                      {doc.page_count} pages • {formatBytes(doc.size_bytes)} • {formatDate(doc.uploaded_at)}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {isIndexed ? (
                    <span className="inline-flex items-center gap-1 text-[10px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-2 py-0.5 rounded-full">
                      <Layers className="w-2.5 h-2.5" />
                      Indexed
                    </span>
                  ) : (
                    <span className="text-[10px] font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20 px-2 py-0.5 rounded-full">
                      Ready to Index
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

