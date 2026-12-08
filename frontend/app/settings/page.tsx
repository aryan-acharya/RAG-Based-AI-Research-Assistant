"use client";

import React, { useState, useEffect, useCallback } from "react";
import {
  Cpu,
  Activity,
  Layers,
  Database,
  RefreshCw,
  CheckCircle2,
  XCircle,
  AlertCircle,
  Play,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { apiClient } from "@/lib/api";
import { DiagnosticsResponse } from "@/types/api";

type BackendState = "loading" | "connected" | "unavailable";

export default function SettingsPage() {
  const [backendState, setBackendState] = useState<BackendState>("loading");
  const [diagnostics, setDiagnostics] = useState<DiagnosticsResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isTestingGen, setIsTestingGen] = useState(false);

  const loadDiagnostics = useCallback(async (testGeneration = false) => {
    if (testGeneration) {
      setIsTestingGen(true);
    } else {
      setBackendState("loading");
    }
    setErrorMessage(null);

    try {
      const diag = await apiClient.getDiagnostics(testGeneration);
      setDiagnostics(diag);
      setBackendState(diag.backend_status === "healthy" ? "connected" : "unavailable");
    } catch (err: unknown) {
      if (!testGeneration) {
        setBackendState("unavailable");
        setDiagnostics(null);
      }
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to reach backend diagnostics."
      );
    } finally {
      if (testGeneration) {
        setIsTestingGen(false);
      }
    }
  }, []);

  useEffect(() => {
    loadDiagnostics(false);
  }, [loadDiagnostics]);

  const ollama = diagnostics?.ollama;

  return (
    <AppShell
      title="Settings & System Diagnostics"
      subtitle="Live connectivity, vector store metrics, and Ollama inference readiness"
      actions={
        <button
          type="button"
          onClick={() => loadDiagnostics(false)}
          disabled={backendState === "loading" || isTestingGen}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0d1527] hover:bg-[#111c34] border border-[#1e2f52] text-xs font-medium text-slate-200 transition-colors disabled:opacity-50"
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${
              backendState === "loading" ? "animate-spin text-blue-400" : "text-blue-400"
            }`}
          />
          <span>Refresh Diagnostics</span>
        </button>
      }
    >
      <div className="max-w-3xl mx-auto space-y-6">
        {errorMessage && (
          <div
            role="alert"
            className="p-4 rounded-xl bg-red-950/30 border border-red-500/30 text-xs text-red-200 flex items-start gap-3"
          >
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <div className="min-w-0 flex-1">
              <p className="font-semibold text-red-300">Diagnostics Notice</p>
              <p className="mt-0.5 text-red-300/90 break-words">{errorMessage}</p>
            </div>
          </div>
        )}

        {/* Backend Connection Diagnostics */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-6 glow-card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#15203b]">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center">
                <Activity className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  FastAPI Backend Service
                </h3>
                <p className="text-xs text-slate-400">
                  API server connectivity and FAISS persistence status
                </p>
              </div>
            </div>

            {backendState === "loading" ? (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
                <RefreshCw className="w-3 h-3 animate-spin" />
                Checking...
              </span>
            ) : backendState === "connected" ? (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
                Connected
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-red-500/10 text-red-400 border border-red-500/20">
                <XCircle className="w-3 h-3" />
                Backend Unavailable
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Application</span>
              <p className="font-semibold text-slate-200 mt-1">
                {diagnostics?.application || "—"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Backend API Version</span>
              <p className="font-semibold text-slate-200 mt-1 font-mono">
                {diagnostics?.version ? `v${diagnostics.version}` : "—"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Indexed Documents</span>
              <p className="font-semibold text-slate-200 mt-1 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-blue-400" />
                {diagnostics ? `${diagnostics.total_documents} document(s)` : "—"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">FAISS Total Chunks</span>
              <p className="font-semibold text-slate-200 mt-1 flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5 text-indigo-400" />
                {diagnostics ? `${diagnostics.total_chunks} passage(s)` : "—"}
              </p>
            </div>
          </div>
        </div>

        {/* Ollama & LLM Readiness Card */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-6 glow-card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#15203b]">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 flex items-center justify-center">
                <Cpu className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Ollama &amp; {ollama?.configured_model || diagnostics?.default_model || "Qwen3"} Diagnostics
                </h3>
                <p className="text-xs text-slate-400">
                  Local LLM reachability, model installation, and generation verification
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => loadDiagnostics(true)}
              disabled={backendState !== "connected" || isTestingGen}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors"
            >
              {isTestingGen ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  Testing Generation...
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  Run Generation Check
                </>
              )}
            </button>
          </div>

          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300 font-medium">Ollama Service</span>
              {!ollama ? (
                <span className="text-slate-400 font-mono">Unknown</span>
              ) : ollama.ollama_reachable ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-400 font-semibold">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Reachable ({ollama.ollama_host})
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-red-400 font-semibold">
                  <XCircle className="w-3.5 h-3.5" />
                  Unreachable
                </span>
              )}
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300 font-medium">
                Configured Model ({ollama?.configured_model || diagnostics?.default_model || "qwen3:1.7b"})
              </span>
              {!ollama ? (
                <span className="text-slate-400 font-mono">Unknown</span>
              ) : ollama.model_installed ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-400 font-semibold">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Installed
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-amber-400 font-semibold">
                  <AlertCircle className="w-3.5 h-3.5" />
                  Not Installed
                </span>
              )}
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300 font-medium">Live Generation Test</span>
              {!ollama || !ollama.generation_tested ? (
                <span className="text-slate-400">Not run yet</span>
              ) : ollama.generation_ok ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-400 font-semibold font-mono">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Passed ({((ollama.generation_latency_ms || 0) / 1000).toFixed(2)}s)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-red-400 font-semibold">
                  <XCircle className="w-3.5 h-3.5" />
                  Failed
                </span>
              )}
            </div>

            {ollama?.error && (
              <div className="p-3 rounded-lg bg-red-950/30 border border-red-500/30 text-red-300 break-words">
                {ollama.error}
              </div>
            )}
          </div>
        </div>

        {/* RAG Engine Parameters */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-6 glow-card space-y-4">
          <div className="pb-3 border-b border-[#15203b]">
            <h3 className="text-sm font-semibold text-slate-100">
              Active Pipeline Configuration (Read-Only)
            </h3>
            <p className="text-xs text-slate-400">
              Backend-enforced parameters reported by FastAPI
            </p>
          </div>

          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Sentence Transformer Embedder</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                {diagnostics?.embedding_model || "sentence-transformers/all-MiniLM-L6-v2"}
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Vector Index Engine</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                FAISS IndexFlatIP ({diagnostics?.embedding_dimension || 384}-d)
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Default Chunk Size</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                {diagnostics?.chunk_size ?? 500} characters
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Default Chunk Overlap</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                {diagnostics?.chunk_overlap ?? 100} characters
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Generation Queue Concurrency</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                Max Concurrent:{" "}
                {diagnostics?.generation_queue?.max_concurrent_generations ?? 1}{" "}
                ({diagnostics?.generation_queue?.active_generations ?? 0} active,{" "}
                {diagnostics?.generation_queue?.queued_requests ?? 0} queued)
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <span className="text-slate-300">Context / Output Limits</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                top_k={diagnostics?.default_top_k ?? 3} • num_ctx=
                {diagnostics?.num_ctx ?? 2048} • num_predict=
                {diagnostics?.num_predict ?? 384} • keep_alive=
                {diagnostics?.keep_alive ?? "5m"}
              </span>
            </div>

            <div className="flex items-center justify-between py-2">
              <span className="text-slate-300">Host RAM &amp; Backend RSS</span>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                {diagnostics?.memory?.available_ram_mb != null &&
                diagnostics?.memory?.total_ram_mb != null
                  ? `${diagnostics.memory.available_ram_mb.toFixed(0)} MB free / ${diagnostics.memory.total_ram_mb.toFixed(0)} MB (${diagnostics.memory.used_ram_percent?.toFixed(1) ?? "?"}% used) • RSS ${diagnostics.memory.process_rss_mb?.toFixed(0) ?? "?"} MB`
                  : "Telemetry unavailable"}
              </span>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
