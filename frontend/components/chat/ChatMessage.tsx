"use client";

import React, { useState } from "react";
import {
  Sparkles,
  User,
  Layers,
  ChevronDown,
  ChevronUp,
  Bookmark,
  Clock,
  RefreshCw,
  AlertCircle,
} from "lucide-react";
import { CitationCard } from "./CitationCard";
import { QueryResponse } from "@/types/api";

export interface ChatMessageData {
  id: string;
  role: "user" | "assistant";
  content: string;
  responseMeta?: QueryResponse;
  timestamp: string;
  isError?: boolean;
  retryQuestion?: string;
}

interface ChatMessageProps {
  message: ChatMessageData;
  onRetry?: (question: string) => void;
  isBusy?: boolean;
}

/**
 * Renders inline formatting: **bold**, `code`, and [Source N] citation chips.
 */
function renderInlineSegments(text: string): React.ReactNode[] {
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\[(?:Sources?)\s+[^\]]+\])/gi;
  const parts = text.split(tokenRegex);

  return parts.map((part, idx) => {
    if (!part) return null;

    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-slate-100">
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={idx}
          className="px-1.5 py-0.5 rounded bg-[#111c34] border border-[#1e2f52] text-blue-300 font-mono text-[11px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    if (/^\[(?:Sources?)\s+[^\]]+\]$/i.test(part)) {
      return (
        <span
          key={idx}
          className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-blue-500/15 border border-blue-500/30 text-blue-300 font-mono text-[11px] font-medium"
        >
          {part}
        </span>
      );
    }

    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function FormattedAnswer({ content }: { content: string }) {
  const blocks = content.split(/\n{2,}/);

  return (
    <div className="space-y-2.5 text-xs sm:text-sm text-slate-200 leading-relaxed break-words">
      {blocks.map((block, blockIdx) => {
        const lines = block.split("\n").filter((l) => l.trim().length > 0);
        if (lines.length === 0) return null;

        const isBulletBlock = lines.every((l) => /^\s*[-*•]\s+/.test(l));
        if (isBulletBlock) {
          return (
            <ul key={blockIdx} className="list-disc list-inside space-y-1 pl-1">
              {lines.map((line, liIdx) => (
                <li key={liIdx} className="text-slate-200">
                  {renderInlineSegments(line.replace(/^\s*[-*•]\s+/, ""))}
                </li>
              ))}
            </ul>
          );
        }

        const isNumberedBlock = lines.every((l) => /^\s*\d+\.\s+/.test(l));
        if (isNumberedBlock) {
          return (
            <ol key={blockIdx} className="list-decimal list-inside space-y-1 pl-1">
              {lines.map((line, liIdx) => (
                <li key={liIdx} className="text-slate-200">
                  {renderInlineSegments(line.replace(/^\s*\d+\.\s+/, ""))}
                </li>
              ))}
            </ol>
          );
        }

        return (
          <p key={blockIdx} className="whitespace-pre-wrap">
            {renderInlineSegments(block)}
          </p>
        );
      })}
    </div>
  );
}

export function ChatMessage({ message, onRetry, isBusy = false }: ChatMessageProps) {
  const [showAllRetrieved, setShowAllRetrieved] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end mb-4">
        <div className="flex items-start gap-3 max-w-xl min-w-0">
          <div className="bg-blue-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 text-xs sm:text-sm shadow-md shadow-blue-600/20 leading-relaxed break-words whitespace-pre-wrap">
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
  const durationSec =
    typeof meta?.processing_time_ms === "number"
      ? (meta.processing_time_ms / 1000).toFixed(1)
      : null;
  const queueWaitMs = meta?.timings_ms?.queue_wait_ms;
  const retrievalMs =
    typeof meta?.timings_ms?.embedding_ms === "number" ||
    typeof meta?.timings_ms?.retrieval_ms === "number"
      ? (meta?.timings_ms?.embedding_ms || 0) +
        (meta?.timings_ms?.retrieval_ms || 0)
      : null;
  const ollamaMs = meta?.timings_ms?.ollama_roundtrip_ms;

  return (
    <div className="flex items-start gap-3 mb-6">
      <div
        className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 shadow-md ${
          message.isError
            ? "bg-red-950/60 border border-red-500/40 text-red-300"
            : "bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-blue-500/20"
        }`}
      >
        {message.isError ? (
          <AlertCircle className="w-4 h-4" />
        ) : (
          <Sparkles className="w-4 h-4 text-blue-100" />
        )}
      </div>

      <div className="flex-1 min-w-0 space-y-4">
        <div
          className={`bg-[#0d1527] border rounded-2xl rounded-tl-sm p-4 sm:p-5 glow-card space-y-4 ${
            message.isError ? "border-red-500/30" : "border-[#1e2f52]"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#15203b]">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold text-slate-200">
                AI Research Assistant
              </span>
              <span className="text-[10px] font-mono bg-blue-500/10 text-blue-400 border border-blue-500/20 px-1.5 py-0.5 rounded">
                {meta?.model || "qwen3:1.7b"}
              </span>
              {durationSec && (
                <span
                  title={
                    ollamaMs !== undefined
                      ? `Retrieval: ${retrievalMs?.toFixed(0) ?? 0}ms · Queue wait: ${queueWaitMs?.toFixed(0) ?? 0}ms · LLM: ${(ollamaMs / 1000).toFixed(2)}s`
                      : undefined
                  }
                  className="inline-flex items-center gap-1 text-[10px] font-mono bg-[#111c34] text-slate-300 border border-[#1e2f52] px-1.5 py-0.5 rounded"
                >
                  <Clock className="w-2.5 h-2.5 text-slate-400" />
                  {durationSec}s
                  {typeof queueWaitMs === "number" && queueWaitMs >= 100 && (
                    <span className="text-amber-300">
                      (queued {(queueWaitMs / 1000).toFixed(1)}s)
                    </span>
                  )}
                </span>
              )}
            </div>
            <span className="text-[10px] text-slate-400 font-mono">
              {message.timestamp}
            </span>
          </div>

          <FormattedAnswer content={message.content} />

          {/* Retry Button on Failed Messages */}
          {message.isError && message.retryQuestion && onRetry && (
            <div className="pt-1 flex items-center gap-2">
              <button
                type="button"
                onClick={() => onRetry(message.retryQuestion!)}
                disabled={isBusy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Retry Question
              </button>
            </div>
          )}

          {/* Verified Citations Section */}
          {verifiedCitations.length > 0 && (
            <div className="pt-4 border-t border-[#15203b] space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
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
                aria-expanded={showAllRetrieved}
                className="text-[11px] text-slate-400 hover:text-slate-200 flex items-center gap-1.5 font-medium transition-colors"
              >
                <Layers className="w-3.5 h-3.5 text-slate-400" />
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
