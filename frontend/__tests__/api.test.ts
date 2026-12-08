import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { ApiClientError, getApiBaseUrl } from "../lib/api.ts";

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
});
