import React from "react";
import Link from "next/link";
import { UploadCloud, MessageSquare, Cpu } from "lucide-react";
import { IndexStatusResponse } from "@/types/api";

interface QuickActionsProps {
  indexStatus: IndexStatusResponse | null;
}

export function QuickActions({ indexStatus }: QuickActionsProps) {
  return (
    <div className="space-y-6">
      {/* Quick Launch Card */}
      <div className="bg-[#0d1527] border border-[#1e2f52] rounded-xl p-5 glow-card">
        <h2 className="text-sm font-semibold text-slate-100 mb-1">
          Quick Actions
        </h2>
        <p className="text-xs text-slate-400 mb-4">
          Perform research tasks directly
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <Link
            href="/upload"
            className="flex items-start gap-3 p-3.5 rounded-lg bg-[#111c34] border border-[#1e2f52] hover:border-blue-500/40 hover:bg-[#152342] transition-all group"
          >
            <div className="w-8 h-8 rounded-lg bg-blue-600/20 text-blue-400 flex items-center justify-center shrink-0 group-hover:scale-105 transition-transform">
              <UploadCloud className="w-4 h-4" />
            </div>
            <div>
              <p className="text-xs font-semibold text-slate-200 group-hover:text-blue-300">
                Upload Paper
              </p>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Add PDF files up to 25MB
              </p>
            </div>
          </Link>

          <Link
            href="/chat"
            className="flex items-start gap-3 p-3.5 rounded-lg bg-[#111c34] border border-[#1e2f52] hover:border-blue-500/40 hover:bg-[#152342] transition-all group"
          >
            <div className="w-8 h-8 rounded-lg bg-indigo-600/20 text-indigo-400 flex items-center justify-center shrink-0 group-hover:scale-105 transition-transform">
              <MessageSquare className="w-4 h-4" />
            </div>
            <div>
              <p className="text-xs font-semibold text-slate-200 group-hover:text-indigo-300">
                Research Chat
              </p>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Grounded Q&A with citations
              </p>
            </div>
          </Link>
        </div>
      </div>

      {/* RAG Engine Specification Card */}
      <div className="bg-[#0d1527] border border-[#1e2f52] rounded-xl p-5 glow-card">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-blue-400" />
            <h2 className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
              RAG Pipeline Specs
            </h2>
          </div>
          <span className="text-[10px] font-mono bg-blue-500/10 text-blue-400 border border-blue-500/20 px-1.5 py-0.5 rounded">
            Ollama Qwen3
          </span>
        </div>

        <div className="space-y-2 text-xs">
          <div className="flex justify-between py-1 border-b border-[#15203b]">
            <span className="text-slate-400">Embedding Model</span>
            <span className="font-mono text-slate-300 text-[11px]">
              all-MiniLM-L6-v2
            </span>
          </div>
          <div className="flex justify-between py-1 border-b border-[#15203b]">
            <span className="text-slate-400">Vector Dimension</span>
            <span className="font-mono text-slate-300 text-[11px]">
              {indexStatus?.embedding_dimension || 384}-d
            </span>
          </div>
          <div className="flex justify-between py-1 border-b border-[#15203b]">
            <span className="text-slate-400">Similarity Metric</span>
            <span className="font-mono text-slate-300 text-[11px]">
              FAISS IndexFlatIP (Cosine)
            </span>
          </div>
          <div className="flex justify-between py-1 border-b border-[#15203b]">
            <span className="text-slate-400">Total Indexed Chunks</span>
            <span className="font-mono text-slate-300 text-[11px]">
              {indexStatus?.total_chunks ?? 0}
            </span>
          </div>
          <div className="flex justify-between py-1">
            <span className="text-slate-400">Language Model</span>
            <span className="font-mono text-slate-300 text-[11px]">
              qwen3:4b (Local)
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

