import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  apiClient,
  ApiClientError,
  getApiBaseUrl,
  QUERY_TIMEOUT_MS,
  SLOW_MODEL_QUERY_TIMEOUT_MS,
} from "../lib/api.ts";

describe("API Client & Error Handling", () => {
  describe("ApiClientError", () => {
    it("constructs an error with status and detail message", () => {
      const error = new ApiClientError(404, "Document 'sample.pdf' not found.");
      assert.equal(error.name, "ApiClientError");
      assert.equal(error.status, 404);
      assert.equal(error.detail, "Document 'sample.pdf' not found.");
      assert.equal(error.message, "Document 'sample.pdf' not found.");
      assert.equal(error.isTimeout, false);
      assert.equal(error.isAborted, false);
    });

    it("handles 503 service unavailable error appropriately", () => {
      const error = new ApiClientError(503, "Ollama service connection refused.");
      assert.equal(error.status, 503);
      assert.ok(error.detail.includes("Ollama"));
    });

    it("handles status 0 for network connection failure", () => {
      const error = new ApiClientError(0, "Failed to connect to backend server.");
      assert.equal(error.status, 0);
      assert.ok(error.message.includes("connect"));
    });

    it("tracks timeout and abort flags accurately", () => {
      const timeoutErr = new ApiClientError(408, "Request timed out", { isTimeout: true });
      assert.equal(timeoutErr.isTimeout, true);
      assert.equal(timeoutErr.isAborted, false);

      const abortErr = new ApiClientError(499, "Request cancelled", { isAborted: true });
      assert.equal(abortErr.isAborted, true);
      assert.equal(abortErr.isTimeout, false);
    });
  });

  describe("getApiBaseUrl", () => {
    it("resolves default backend URL in node runtime", () => {
      const url = getApiBaseUrl();
      assert.ok(typeof url === "string");
      assert.ok(url.startsWith("http"));
    });

    it("honors NEXT_PUBLIC_BACKEND_URL environment variable when set", () => {
      const prev = process.env.NEXT_PUBLIC_BACKEND_URL;
      try {
        process.env.NEXT_PUBLIC_BACKEND_URL = "http://api.research.internal:8000/";
        const url = getApiBaseUrl();
        assert.equal(url, "http://api.research.internal:8000");
      } finally {
        if (prev === undefined) {
          delete process.env.NEXT_PUBLIC_BACKEND_URL;
        } else {
          process.env.NEXT_PUBLIC_BACKEND_URL = prev;
        }
      }
    });
  });

  describe("queryDocuments & getQueryStatus", () => {
    it("exposes optimized default timeouts for fast and fallback models", () => {
      assert.equal(QUERY_TIMEOUT_MS, 120_000);
      assert.equal(SLOW_MODEL_QUERY_TIMEOUT_MS, 190_000);
    });

    it("sends top_k=3 default and optional model override to /api/query", async () => {
      const originalFetch = globalThis.fetch;
      let capturedUrl = "";
      let capturedBody = "";

      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        capturedUrl = String(input);
        capturedBody = String(init?.body ?? "");
        return new Response(
          JSON.stringify({
            question: "Test?",
            answer: "Verified [Source 1].",
            citations: [],
            retrieved_chunks: [],
            model: "qwen3:4b",
            total_citations: 0,
            total_retrieved: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }) as typeof fetch;

      try {
        const res = await apiClient.queryDocuments("Test?", 3, {
          model: "qwen3:4b",
        });
        assert.ok(capturedUrl.endsWith("/api/query"));
        assert.deepEqual(JSON.parse(capturedBody), {
          question: "Test?",
          top_k: 3,
          model: "qwen3:4b",
        });
        assert.equal(res.model, "qwen3:4b");
      } finally {
        globalThis.fetch = originalFetch;
      }
    });

    it("polls /api/query/status for queue and memory diagnostics", async () => {
      const originalFetch = globalThis.fetch;
      let capturedUrl = "";

      globalThis.fetch = (async (input: RequestInfo | URL) => {
        capturedUrl = String(input);
        return new Response(
          JSON.stringify({
            max_concurrent_generations: 1,
            active_generations: 1,
            queued_requests: 2,
            active_request_id: "abc123",
            waiting_request_ids: ["def456", "ghi789"],
            active_elapsed_ms: 1450.2,
            memory: {
              total_ram_mb: 5996.0,
              available_ram_mb: 1200.0,
              used_ram_percent: 80.0,
              process_rss_mb: 390.0,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }) as typeof fetch;

      try {
        const status = await apiClient.getQueryStatus();
        assert.ok(capturedUrl.endsWith("/api/query/status"));
        assert.equal(status.max_concurrent_generations, 1);
        assert.equal(status.queued_requests, 2);
      } finally {
        globalThis.fetch = originalFetch;
      }
    });
  });
});
