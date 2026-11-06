"use client";

import React, { useState } from "react";
import { Search, X, FileText } from "lucide-react";
import { apiClient } from "@/lib/api";
import { SearchResultItem } from "@/types/api";
import { formatScore } from "@/lib/utils";

interface SemanticSearchModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export function SemanticSearchModal({ isOpen, onClose }: SemanticSearchModalProps) {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [results, setResults] = useState<SearchResultItem[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [searched, setSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!query.trim()) return;

    setIsSearching(true);
    setError(null);
    try {
      const res = await apiClient.searchDocuments(query.trim(), topK);
      setResults(res.results || []);
      setSearched(true);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setIsSearching(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
      <div className="bg-[#0a0f1d] border border-[#1e2f52] rounded-2xl w-full max-w-3xl max-h-[85vh] flex flex-col shadow-2xl glow-card overflow-hidden">
        {/* Modal Header */}
        <div className="p-4 sm:p-5 border-b border-[#15203b] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center">
              <Search className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                Semantic Vector Search
              </h3>
              <p className="text-xs text-slate-400">
                Direct cosine similarity retrieval over indexed passages
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg bg-[#111c34] text-slate-400 hover:text-white border border-[#1e2f52]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Search Input Bar */}
        <form onSubmit={handleSearch} className="p-4 border-b border-[#15203b] bg-[#0d1527] space-y-3">
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Enter a research topic, keyword, or concept to retrieve matching passages..."
                className="w-full bg-[#111c34] border border-[#1e2f52] focus:border-blue-500 rounded-lg pl-10 pr-4 py-2 text-xs sm:text-sm text-slate-100 placeholder-slate-500 outline-none transition-colors"
                autoFocus
              />
            </div>
            <button
              type="submit"
              disabled={isSearching || !query.trim()}
              className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs sm:text-sm font-medium text-white transition-colors shrink-0 flex items-center gap-1.5"
            >
              {isSearching ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Searching...
                </>
              ) : (
                "Search"
              )}
            </button>
          </div>

          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Retrieval depth:</span>
            <div className="flex items-center gap-2">
              {[3, 5, 10].map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setTopK(k)}
                  className={`px-2 py-0.5 rounded text-[11px] font-mono transition-colors ${
                    topK === k
                      ? "bg-blue-600 text-white font-semibold"
                      : "bg-[#111c34] text-slate-400 hover:text-slate-200 border border-[#1e2f52]"
                  }`}
                >
                  Top {k}
                </button>
              ))}
            </div>
          </div>
        </form>

        {/* Results Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {error && (
            <div className="p-3 rounded-lg bg-red-950/40 border border-red-500/30 text-red-300 text-xs">
              {error}
            </div>
          )}

          {isSearching ? (
            <div className="py-12 text-center text-slate-400 text-xs">
              <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-2" />
              Generating query embedding and querying FAISS IndexFlatIP...
            </div>
          ) : searched && results.length === 0 ? (
            <div className="py-12 text-center text-slate-400 text-xs">
              No matching passages found. Ensure documents are indexed.
            </div>
          ) : !searched ? (
            <div className="py-12 text-center text-slate-500 text-xs">
              Type a research query above to inspect raw similarity retrieval scores.
            </div>
          ) : (
            results.map((item) => (
              <div
                key={item.chunk_id}
                className="p-3.5 rounded-xl bg-[#0d1527] border border-[#1e2f52] hover:border-[#2d4575] transition-all space-y-2 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <FileText className="w-3.5 h-3.5 text-blue-400 shrink-0" />
                    <span className="font-semibold text-slate-200 truncate">
                      {item.source}
                    </span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20 font-mono shrink-0">
                      Page {item.page_number}
                    </span>
                  </div>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-semibold shrink-0">
                    Score: {formatScore(item.score)}
                  </span>
                </div>
                <p className="text-slate-300 leading-relaxed font-serif text-[12px] bg-[#070b14]/50 p-2.5 rounded-lg border border-[#15203b]">
                  {item.text}
                </p>
                <div className="flex justify-between text-[10px] font-mono text-slate-500">
                  <span>Chunk ID: {item.chunk_id}</span>
                  <span>Chunk Index: #{item.chunk_index}</span>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

