"use client";

import React, { useState } from "react";
import {
  Sparkles,
  User,
  Layers,
  ChevronDown,
  ChevronUp,
  Bookmark,
} from "lucide-react";
import { CitationCard } from "./CitationCard";
import { QueryResponse } from "@/types/api";

export interface ChatMessageData {
  id: string;
  role: "user" | "assistant";
  content: string;
  responseMeta?: QueryResponse;
  timestamp: string;
}

interface ChatMessageProps {
  message: ChatMessageData;
}

export function ChatMessage({ message }: ChatMessageProps) {
  const [showAllRetrieved, setShowAllRetrieved] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end mb-4">
        <div className="flex items-start gap-3 max-w-xl">
          <div className="bg-blue-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 text-xs sm:text-sm shadow-md shadow-blue-600/20 leading-relaxed">
            {message.content}
          </div>
          <div className="w-8 h-8 rounded-xl bg-[#111c34] border border-[#1e2f52] text-blue-400 flex items-center justify-center shrink-0">
            <User className="w-4 h-4" />
          </div>
        </div>
      </div>
    );
  }

  const meta = message.responseMeta;
  const verifiedCitations = meta?.citations || [];
  const allRetrieved = meta?.retrieved_chunks || [];

  return (
    <div className="flex items-start gap-3 mb-6">
      <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white flex items-center justify-center shrink-0 shadow-md shadow-blue-500/20">
        <Sparkles className="w-4 h-4 text-blue-100" />
      </div>

      <div className="flex-1 min-w-0 space-y-4">
        {/* Main Assistant Answer Card */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl rounded-tl-sm p-4 sm:p-5 glow-card space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-[#15203b]">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-slate-200">
                AI Research Assistant
              </span>
              <span className="text-[10px] font-mono bg-blue-500/10 text-blue-400 border border-blue-500/20 px-1.5 py-0.5 rounded">
                {meta?.model || "qwen3:4b"}
              </span>
            </div>
            <span className="text-[10px] text-slate-500 font-mono">
              {message.timestamp}
            </span>
          </div>

          {/* Formatted Answer Content */}
          <div className="text-xs sm:text-sm text-slate-200 leading-relaxed whitespace-pre-wrap font-sans">
            {message.content}
          </div>

          {/* Verified Citations Section */}
          {verifiedCitations.length > 0 && (
            <div className="pt-4 border-t border-[#15203b] space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                  <Bookmark className="w-3.5 h-3.5 text-blue-400" />
                  Verified Citations ({verifiedCitations.length})
                </span>
                <span className="text-[10px] text-slate-400">
                  Strictly grounded from indexed passages
                </span>
              </div>

              <div className="grid grid-cols-1 gap-2">
                {verifiedCitations.map((citation, idx) => (
                  <CitationCard key={citation.chunk_id || idx} citation={citation} />
                ))}
              </div>
            </div>
          )}

          {/* Expandable All Retrieved Chunks Context */}
          {allRetrieved.length > 0 && (
            <div className="pt-2">
              <button
                type="button"
                onClick={() => setShowAllRetrieved(!showAllRetrieved)}
                className="text-[11px] text-slate-400 hover:text-slate-200 flex items-center gap-1.5 font-medium transition-colors"
              >
                <Layers className="w-3.5 h-3.5 text-slate-500" />
                <span>
                  {showAllRetrieved
                    ? "Hide all retrieved passages"
                    : `View full retrieved context (${allRetrieved.length} chunks)`}
                </span>
                {showAllRetrieved ? (
                  <ChevronUp className="w-3 h-3" />
                ) : (
                  <ChevronDown className="w-3 h-3" />
                )}
              </button>

              {showAllRetrieved && (
                <div className="mt-3 space-y-2 pt-2 border-t border-[#15203b]">
                  <p className="text-[10px] text-slate-400 italic">
                    The following passages were retrieved from the FAISS vector index by semantic similarity:
                  </p>
                  <div className="space-y-2">
                    {allRetrieved.map((chunk, idx) => (
                      <CitationCard key={`all-${chunk.chunk_id}-${idx}`} citation={chunk} />
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

