"use client";

import React, { useState, useRef, useEffect } from "react";
import Link from "next/link";
import {
  Sparkles,
  Trash2,
  AlertCircle,
  UploadCloud,
  FileText,
  Sliders,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { ChatMessage, ChatMessageData } from "@/components/chat/ChatMessage";
import { ChatInput } from "@/components/chat/ChatInput";
import { apiClient, ApiClientError } from "@/lib/api";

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
  const [topK, setTopK] = useState(5);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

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
    setInputValue("");
    setIsLoading(true);

    try {
      const response = await apiClient.queryDocuments(question, topK);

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
    } catch (err: unknown) {
      let message = "An unexpected error occurred while querying the RAG engine.";
      if (err instanceof ApiClientError) {
        message = err.detail;
      } else if (err instanceof Error) {
        message = err.message;
      }

      setErrorNotice(message);

      // Add assistant error message
      const errorMsg: ChatMessageData = {
        id: `assistant-error-${Date.now()}`,
        role: "assistant",
        content: `Error: ${message}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleClearChat = () => {
    setMessages([]);
    setErrorNotice(null);
  };

  return (
    <AppShell
      title="AI Research Chat"
      subtitle="Strictly grounded question-answering with anti-fabrication citations"
      actions={
        <div className="flex items-center gap-2">
          {/* Top-K Selector */}
          <div className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] border border-[#1e2f52] text-xs text-slate-300">
            <Sliders className="w-3.5 h-3.5 text-blue-400" />
            <span className="text-slate-400">Context:</span>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={isLoading}
              className="bg-transparent text-slate-200 font-mono outline-none cursor-pointer"
            >
              <option value={3} className="bg-[#0a0f1d]">Top 3 Chunks</option>
              <option value={5} className="bg-[#0a0f1d]">Top 5 Chunks</option>
              <option value={10} className="bg-[#0a0f1d]">Top 10 Chunks</option>
            </select>
          </div>

          {messages.length > 0 && (
            <button
              onClick={handleClearChat}
              disabled={isLoading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] hover:bg-red-950/30 text-slate-400 hover:text-red-300 border border-[#1e2f52] hover:border-red-500/30 text-xs transition-colors"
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
              </div>

              {/* Starter Question Chips */}
              <div className="w-full max-w-xl space-y-2">
                <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">
                  Suggested Research Questions
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => handleSend(q)}
                      className="p-3 rounded-xl bg-[#0d1527] border border-[#1e2f52] hover:border-blue-500/50 hover:bg-[#111c34] text-xs text-slate-300 hover:text-white transition-all text-left flex items-start gap-2 group"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-blue-400 mt-0.5 shrink-0 group-hover:scale-110 transition-transform" />
                      <span className="line-clamp-2">{q}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="pt-2 flex items-center gap-3 text-xs text-slate-500">
                <Link
                  href="/upload"
                  className="inline-flex items-center gap-1.5 text-blue-400 hover:underline"
                >
                  <UploadCloud className="w-3.5 h-3.5" />
                  Upload more papers
                </Link>
                <span>•</span>
                <Link
                  href="/documents"
                  className="inline-flex items-center gap-1.5 text-slate-400 hover:text-slate-200"
                >
                  <FileText className="w-3.5 h-3.5" />
                  View indexed documents
                </Link>
              </div>
            </div>
          ) : (
            <>
              {messages.map((msg) => (
                <ChatMessage key={msg.id} message={msg} />
              ))}

              {isLoading && (
                <div className="flex items-start gap-3">
                  <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white flex items-center justify-center shrink-0 animate-pulse">
                    <Sparkles className="w-4 h-4 text-blue-100" />
                  </div>
                  <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl rounded-tl-sm p-4 text-xs text-slate-300 flex items-center gap-3">
                    <div className="w-4 h-4 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
                    <span>Searching FAISS vector store & generating grounded response with Qwen3...</span>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </>
          )}
        </div>

        {/* Error Notice Banner */}
        {errorNotice && (
          <div className="mb-3 p-3.5 rounded-xl bg-red-950/40 border border-red-500/30 text-xs text-red-200 flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <div className="flex-1">
              <p className="font-semibold text-red-300">RAG Generation Notice</p>
              <p className="mt-0.5 text-red-400/90">{errorNotice}</p>
              {errorNotice.toLowerCase().includes("ollama") && (
                <p className="mt-1 text-[11px] text-slate-400">
                  Tip: Ensure Ollama is running (<code className="text-slate-300 font-mono">ollama serve</code>) and the model is pulled (<code className="text-slate-300 font-mono">ollama pull qwen3:4b</code>).
                </p>
              )}
            </div>
            <button
              onClick={() => setErrorNotice(null)}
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
            isLoading={isLoading}
          />
        </div>
      </div>
    </AppShell>
  );
}

