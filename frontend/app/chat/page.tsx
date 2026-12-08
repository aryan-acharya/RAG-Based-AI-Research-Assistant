"use client";

import React, { useState, useRef, useEffect, useCallback } from "react";
import Link from "next/link";
import {
  Sparkles,
  Trash2,
  AlertCircle,
  UploadCloud,
  FileText,
  Sliders,
  Database,
  RefreshCw,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { ChatMessage, ChatMessageData } from "@/components/chat/ChatMessage";
import { ChatInput } from "@/components/chat/ChatInput";
import { apiClient, ApiClientError } from "@/lib/api";
import { IndexStatusResponse } from "@/types/api";

const STARTER_QUESTIONS = [
  "What are the main research contributions and findings of the papers?",
  "Can you summarize the methodology and experimental setup?",
  "What baseline models and evaluation metrics were used?",
  "What limitations or future directions did the authors identify?",
];

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatMessageData[]>([]);
  const [inputValue, setInputValue] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [topK, setTopK] = useState(5);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const loadIndexStatus = useCallback(async () => {
    try {
      const status = await apiClient.getIndexStatus();
      setIndexStatus(status);
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    }
  }, []);

  useEffect(() => {
    loadIndexStatus();
  }, [loadIndexStatus]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  useEffect(() => {
    if (!isLoading) {
      setElapsedSec(0);
      return;
    }
    const timer = setInterval(() => {
      setElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [isLoading]);

  const handleCancel = () => {
    abortControllerRef.current?.abort();
  };

  const handleSend = async (questionText?: string) => {
    const question = (questionText || inputValue).trim();
    if (!question || isLoading) return;

    setErrorNotice(null);

    const userMessage: ChatMessageData = {
      id: `user-${Date.now()}`,
      role: "user",
      content: question,
      timestamp: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    setMessages((prev) => [...prev, userMessage]);
    if (!questionText) {
      setInputValue("");
    }
    setIsLoading(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const response = await apiClient.queryDocuments(question, topK, {
        signal: controller.signal,
      });

      const assistantMessage: ChatMessageData = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: response.answer,
        responseMeta: response,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };

      setMessages((prev) => [...prev, assistantMessage]);
      setBackendOffline(false);
    } catch (err: unknown) {
      let message = "An unexpected error occurred while querying the RAG engine.";

      if (err instanceof ApiClientError) {
        if (err.isAborted) {
          message = "Request cancelled. You can edit or resend your question below.";
          setInputValue(question);
        } else if (err.isTimeout) {
          message = `${err.detail} Local inference on CPU/GPU can take longer for large contexts — try reducing Top-K chunks or click Retry.`;
        } else if (err.status === 0) {
          message = err.detail;
          setBackendOffline(true);
        } else {
          message = err.detail;
        }
      } else if (err instanceof Error) {
        message = err.message;
      }

      setErrorNotice(message);

      const errorMsg: ChatMessageData = {
        id: `assistant-error-${Date.now()}`,
        role: "assistant",
        content: message,
        isError: true,
        retryQuestion: question,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      abortControllerRef.current = null;
      setIsLoading(false);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
    setErrorNotice(null);
  };

  const isIndexEmpty = indexStatus !== null && indexStatus.total_chunks === 0;

  return (
    <AppShell
      title="AI Research Chat"
      subtitle="Strictly grounded question-answering with anti-fabrication citations"
      actions={
        <div className="flex items-center gap-2">
          <div className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] border border-[#1e2f52] text-xs text-slate-300">
            <Sliders className="w-3.5 h-3.5 text-blue-400" />
            <label htmlFor="chat-topk-select" className="text-slate-400">
              Context:
            </label>
            <select
              id="chat-topk-select"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={isLoading}
              className="bg-transparent text-slate-200 font-mono outline-none cursor-pointer"
            >
              <option value={3} className="bg-[#0a0f1d]">
                Top 3 Chunks
              </option>
              <option value={5} className="bg-[#0a0f1d]">
                Top 5 Chunks
              </option>
              <option value={10} className="bg-[#0a0f1d]">
                Top 10 Chunks
              </option>
            </select>
          </div>

          {messages.length > 0 && (
            <button
              type="button"
              onClick={handleClearChat}
              disabled={isLoading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] hover:bg-red-950/30 text-slate-400 hover:text-red-300 border border-[#1e2f52] hover:border-red-500/30 text-xs transition-colors disabled:opacity-50"
              title="Clear chat history"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Clear Chat</span>
            </button>
          )}
        </div>
      }
    >
      <div className="flex flex-col h-[calc(100vh-8.5rem)] max-w-4xl mx-auto">
        {/* Empty Vector Store / Backend Offline Notices */}
        {backendOffline && (
          <div className="mb-3 p-3.5 rounded-xl bg-red-950/30 border border-red-500/30 text-xs text-red-200 flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
              <span>
                FastAPI backend is currently unreachable on port 8000. Start it with{" "}
                <code className="font-mono text-red-100">python backend/main.py</code>.
              </span>
            </div>
            <button
              type="button"
              onClick={loadIndexStatus}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-red-900/40 hover:bg-red-800/40 border border-red-700/50 text-[11px] shrink-0"
            >
              <RefreshCw className="w-3 h-3" />
              Retry
            </button>
          </div>
        )}

        {!backendOffline && isIndexEmpty && (
          <div className="mb-3 p-3.5 rounded-xl bg-amber-950/30 border border-amber-500/30 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Database className="w-4 h-4 text-amber-400 shrink-0" />
              <span>
                The FAISS vector index is empty (0 indexed passages). Upload and index a PDF document before asking questions.
              </span>
            </div>
            <Link
              href="/upload"
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-medium text-[11px] shrink-0"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              Upload PDF
            </Link>
          </div>
        )}

        {/* Messages Scroll Area */}
        <div className="flex-1 overflow-y-auto px-1 py-4 space-y-4">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center p-6 space-y-6">
              <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-blue-600/20 to-indigo-600/20 border border-blue-500/30 flex items-center justify-center text-blue-400 shadow-xl shadow-blue-500/10">
                <Sparkles className="w-8 h-8" />
              </div>

              <div className="max-w-md space-y-2">
                <h3 className="text-base sm:text-lg font-bold text-white tracking-tight">
                  Academic Research Assistant
                </h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Ask factual questions regarding your indexed research papers. Every answer is strictly grounded in genuine retrieved passages with verified citations and page provenance.
                </p>
                {indexStatus && indexStatus.total_chunks > 0 && (
                  <p className="text-[11px] font-mono text-emerald-400">
                    {indexStatus.total_documents} paper(s) • {indexStatus.total_chunks} passages indexed and ready
                  </p>
                )}
              </div>

              <div className="w-full max-w-xl space-y-2">
                <p className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                  Suggested Research Questions
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => handleSend(q)}
                      disabled={isLoading}
                      className="p-3 rounded-xl bg-[#0d1527] border border-[#1e2f52] hover:border-blue-500/50 hover:bg-[#111c34] text-xs text-slate-300 hover:text-white transition-all text-left flex items-start gap-2 group disabled:opacity-50"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-blue-400 mt-0.5 shrink-0 group-hover:scale-110 transition-transform" />
                      <span className="line-clamp-2">{q}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="pt-2 flex items-center gap-3 text-xs text-slate-400">
                <Link
                  href="/upload"
                  className="inline-flex items-center gap-1.5 text-blue-400 hover:underline"
                >
                  <UploadCloud className="w-3.5 h-3.5" />
                  Upload papers
                </Link>
                <span>•</span>
                <Link
                  href="/documents"
                  className="inline-flex items-center gap-1.5 text-slate-300 hover:text-white"
                >
                  <FileText className="w-3.5 h-3.5" />
                  View indexed documents
                </Link>
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  message={msg}
                  onRetry={(q) => handleSend(q)}
                  isBusy={isLoading}
                />
              ))}

              {isLoading && (
                <div className="flex items-start gap-3">
                  <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white flex items-center justify-center shrink-0 animate-pulse">
                    <Sparkles className="w-4 h-4 text-blue-100" />
                  </div>
                  <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl rounded-tl-sm p-4 text-xs text-slate-300 space-y-1.5">
                    <div className="flex items-center gap-3">
                      <div className="w-4 h-4 border-2 border-blue-500 border-t-transparent rounded-full animate-spin shrink-0" />
                      <span>
                        Retrieving FAISS passages &amp; generating grounded answer with Qwen3 4B...{" "}
                        <span className="font-mono text-blue-400">{elapsedSec}s</span>
                      </span>
                    </div>
                    {elapsedSec >= 15 && (
                      <p className="text-[11px] text-slate-400 pl-7">
                        Local Qwen3 4B inference typically takes 20–90s depending on context size and GPU memory.
                      </p>
                    )}
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </>
          )}
        </div>

        {/* Error Notice Banner */}
        {errorNotice && (
          <div
            role="alert"
            className="mb-3 p-3.5 rounded-xl bg-red-950/40 border border-red-500/30 text-xs text-red-200 flex items-start gap-2.5"
          >
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <div className="flex-1 min-w-0">
              <p className="font-semibold text-red-300">RAG Generation Notice</p>
              <p className="mt-0.5 text-red-300/90 break-words">{errorNotice}</p>
              {errorNotice.toLowerCase().includes("ollama") && (
                <p className="mt-1 text-[11px] text-slate-400">
                  Tip: Ensure Ollama is running (<code className="text-slate-300 font-mono">ollama serve</code>) and{" "}
                  <code className="text-slate-300 font-mono">qwen3:4b</code> is installed (<code className="text-slate-300 font-mono">ollama pull qwen3:4b</code>).
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => setErrorNotice(null)}
              aria-label="Dismiss error"
              className="text-slate-400 hover:text-white"
            >
              ×
            </button>
          </div>
        )}

        {/* Bottom Input Area */}
        <div className="pt-2">
          <ChatInput
            value={inputValue}
            onChange={setInputValue}
            onSubmit={() => handleSend()}
            onCancel={handleCancel}
            isLoading={isLoading}
          />
        </div>
      </div>
    </AppShell>
  );
}
