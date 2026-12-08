"use client";

import React, { useState } from "react";
import { FileText, ChevronDown, ChevronUp } from "lucide-react";
import { CitationItem } from "@/types/api";
import { formatScore } from "@/lib/utils";

interface CitationCardProps {
  citation: CitationItem;
}

export function CitationCard({ citation }: CitationCardProps) {
  const [isExpanded, setIsExpanded] = useState(false);

  return (
    <div className="rounded-xl bg-[#0a0f1d] border border-[#1e2f52] hover:border-blue-500/40 transition-all text-xs overflow-hidden">
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        aria-expanded={isExpanded}
        className="w-full p-3 flex items-center justify-between gap-2 text-left cursor-pointer bg-[#0e1628]/60 hover:bg-[#111c34] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="font-semibold text-blue-400 bg-blue-500/10 border border-blue-500/20 px-2 py-0.5 rounded text-[11px] font-mono shrink-0">
            {citation.source_id || "Source"}
          </span>
          <div className="flex items-center gap-1.5 min-w-0">
            <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <span
              className="font-medium text-slate-200 truncate max-w-[140px] sm:max-w-xs"
              title={citation.document || citation.source}
            >
              {citation.document || citation.source}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[10px] font-mono bg-[#162445] text-slate-300 px-1.5 py-0.5 rounded border border-[#1e2f52]">
            Page {citation.page_number}
          </span>
          <span className="text-[10px] font-mono text-emerald-400 font-semibold">
            {formatScore(citation.score)}
          </span>
          <span className="text-slate-400 p-0.5" aria-hidden="true">
            {isExpanded ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </span>
        </div>
      </button>

      {isExpanded && (
        <div className="p-3 pt-2 border-t border-[#15203b] bg-[#070b14]/70 space-y-2">
          <p className="text-slate-300 font-serif text-[12px] leading-relaxed whitespace-pre-wrap break-words bg-[#0a0f1d] p-3 rounded-lg border border-[#1e2f52]">
            &ldquo;{citation.text}&rdquo;
          </p>
          <div className="flex flex-wrap justify-between items-center gap-2 text-[10px] text-slate-400 font-mono">
            <span className="break-all">Chunk ID: {citation.chunk_id}</span>
            <span>Index #{citation.chunk_index}</span>
          </div>
        </div>
      )}
    </div>
  );
}
