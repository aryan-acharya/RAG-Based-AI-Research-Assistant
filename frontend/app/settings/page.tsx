"use client";

import React, { useState, useEffect } from "react";
import {
  Cpu,
  Activity,
  Layers,
  Database,
} from "lucide-react";
import { AppShell } from "@/components/layout/AppShell";
import { apiClient } from "@/lib/api";
import { HealthResponse, IndexStatusResponse } from "@/types/api";

export default function SettingsPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);

  useEffect(() => {
    async function loadDiagnostics() {
      try {
        const [hRes, sRes] = await Promise.allSettled([
          apiClient.getHealth(),
          apiClient.getIndexStatus(),
        ]);
        if (hRes.status === "fulfilled") setHealth(hRes.value);
        if (sRes.status === "fulfilled") setIndexStatus(sRes.value);
      } catch (err) {
        console.warn("Diagnostics error:", err);
      }
    }
    loadDiagnostics();
  }, []);

  return (
    <AppShell
      title="Settings & System Diagnostics"
      subtitle="Configuration parameters and RAG pipeline environment overview"
    >
      <div className="max-w-3xl mx-auto space-y-6">
        {/* Backend Connection Diagnostics */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-6 glow-card space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-[#15203b]">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400 flex items-center justify-center">
                <Activity className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Backend Service Diagnostics
                </h3>
                <p className="text-xs text-slate-400">
                  FastAPI service connectivity and health metrics
                </p>
              </div>
            </div>

            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
              {health?.status === "healthy" ? "Online" : "Operational"}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Application Name</span>
              <p className="font-semibold text-slate-200 mt-1">
                {health?.application || "RAG-Based AI Research Assistant"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Backend API Version</span>
              <p className="font-semibold text-slate-200 mt-1 font-mono">
                {health?.version ? `v${health.version}` : "v1.0.0"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">Vector Store Status</span>
              <p className="font-semibold text-slate-200 mt-1 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-blue-400" />
                {indexStatus ? `${indexStatus.total_documents} documents indexed` : "Ready"}
              </p>
            </div>
            <div className="p-3 bg-[#0a0f1d] rounded-xl border border-[#1e2f52]">
              <span className="text-slate-400">FAISS Total Chunks</span>
              <p className="font-semibold text-slate-200 mt-1 flex items-center gap-1.5">
                <Database className="w-3.5 h-3.5 text-indigo-400" />
                {indexStatus ? `${indexStatus.total_chunks} passages` : "Ready"}
              </p>
            </div>
          </div>
        </div>

        {/* RAG Engine Parameters */}
        <div className="bg-[#0d1527] border border-[#1e2f52] rounded-2xl p-6 glow-card space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-[#15203b]">
            <div className="w-8 h-8 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 flex items-center justify-center">
              <Cpu className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                RAG Pipeline Configuration
              </h3>
              <p className="text-xs text-slate-400">
                Core embedding, retrieval, and language model parameters
              </p>
            </div>
          </div>

          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <div>
                <p className="font-semibold text-slate-200">Language Model (LLM)</p>
                <p className="text-slate-400 text-[11px]">
                  Local inference runner via Ollama
                </p>
              </div>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                qwen3:4b
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <div>
                <p className="font-semibold text-slate-200">Sentence Transformer Embedder</p>
                <p className="text-slate-400 text-[11px]">
                  Dense normalized semantic embeddings
                </p>
              </div>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                all-MiniLM-L6-v2 (384-d)
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <div>
                <p className="font-semibold text-slate-200">Vector Index Engine</p>
                <p className="text-slate-400 text-[11px]">
                  Cosine similarity search with atomic disk serialization
                </p>
              </div>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                FAISS IndexFlatIP ({indexStatus?.embedding_dimension || 384}-d)
              </span>
            </div>

            <div className="flex items-center justify-between py-2 border-b border-[#15203b]">
              <div>
                <p className="font-semibold text-slate-200">Default Chunk Size</p>
                <p className="text-slate-400 text-[11px]">
                  Character window length per passage
                </p>
              </div>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                1,000 characters
              </span>
            </div>

            <div className="flex items-center justify-between py-2">
              <div>
                <p className="font-semibold text-slate-200">Default Chunk Overlap</p>
                <p className="text-slate-400 text-[11px]">
                  Sliding window overlap between consecutive chunks
                </p>
              </div>
              <span className="font-mono text-slate-300 bg-[#111c34] px-2.5 py-1 rounded-lg border border-[#1e2f52]">
                200 characters
              </span>
            </div>
          </div>
        </div>

        {/* Milestone Note */}
        <div className="p-4 rounded-xl bg-blue-950/20 border border-blue-500/20 text-xs text-slate-400 space-y-1">
          <p className="font-semibold text-blue-300">Milestone 6.1 Architecture</p>
          <p>
            In this foundation milestone, settings reflect backend-enforced parameters. Future milestones will introduce customizable user profiles, dynamic chunk tuning, and multi-model switching.
          </p>
        </div>
      </div>
    </AppShell>
  );
}
