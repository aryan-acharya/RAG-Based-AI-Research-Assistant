/**
 * FastAPI Backend API Client for RAG-Based AI Research Assistant.
 * Handles network requests, timeouts, cancellations, and typed error translation.
 */

import type {
  DeleteResponse,
  DiagnosticsResponse,
  DocumentIndexResponse,
  DocumentListResponse,
  HealthResponse,
  IndexStatusResponse,
  ProcessDocumentResponse,
  QueryQueueStatusResponse,
  QueryRequest,
  QueryResponse,
  SearchRequest,
  SearchResponse,
  UploadResponse,
} from "../types/api.ts";

export const DEFAULT_API_TIMEOUT_MS = 15_000;
export const UPLOAD_TIMEOUT_MS = 120_000;
export const QUERY_TIMEOUT_MS = 120_000;
export const SLOW_MODEL_QUERY_TIMEOUT_MS = 190_000;

export class ApiClientError extends Error {
  public status: number;
  public detail: string;
  public isTimeout: boolean;
  public isAborted: boolean;

  constructor(
    status: number,
    detail: string,
    options: { isTimeout?: boolean; isAborted?: boolean } = {}
  ) {
    super(detail);
    this.name = "ApiClientError";
    this.status = status;
    this.detail = detail;
    this.isTimeout = Boolean(options.isTimeout);
    this.isAborted = Boolean(options.isAborted);
  }
}

/**
 * Returns the resolved backend API base URL.
 * Uses NEXT_PUBLIC_BACKEND_URL when set; in local browser sessions defaults directly
 * to http://127.0.0.1:8000 so long-running RAG queries bypass Next.js's 30s rewrite timeout.
 */
export function getApiBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_BACKEND_URL) {
    return process.env.NEXT_PUBLIC_BACKEND_URL.replace(/\/$/, "");
  }

  if (typeof window !== "undefined") {
    const host = window.location?.hostname;
    if (host === "localhost" || host === "127.0.0.1") {
      return "http://127.0.0.1:8000";
    }
    return "/backend-api";
  }

  return "http://127.0.0.1:8000";
}

export interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

async function request<T>(
  endpoint: string,
  options: RequestOptions = {}
): Promise<T> {
  const { timeoutMs = DEFAULT_API_TIMEOUT_MS, signal: externalSignal, ...fetchOptions } = options;
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${endpoint.startsWith("/") ? endpoint : `/${endpoint}`}`;

  const headers = new Headers(fetchOptions.headers || {});
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }

  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      throw new ApiClientError(499, "Request was cancelled by the user.", {
        isAborted: true,
      });
    }
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }

  const timeoutId =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;

  let response: Response;
  try {
    response = await fetch(url, {
      ...fetchOptions,
      headers,
      signal: controller.signal,
    });
  } catch (err: unknown) {
    if (timedOut) {
      throw new ApiClientError(
        408,
        `Request timed out after ${Math.round(timeoutMs / 1000)}s while waiting for backend response.`,
        { isTimeout: true }
      );
    }
    if (
      externalSignal?.aborted ||
      (err instanceof Error && err.name === "AbortError")
    ) {
      throw new ApiClientError(499, "Request was cancelled.", {
        isAborted: true,
      });
    }
    const message =
      err instanceof Error ? err.message : "Network connection failure";
    throw new ApiClientError(
      0,
      `Failed to connect to backend server at ${baseUrl}. Ensure FastAPI is running on port 8000. (${message})`
    );
  } finally {
    if (timeoutId !== null) clearTimeout(timeoutId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }

  if (!response.ok) {
    let errorDetail = `Request failed with HTTP status ${response.status} ${response.statusText}`;
    try {
      const errorJson = await response.json();
      if (errorJson && typeof errorJson.detail === "string") {
        errorDetail = errorJson.detail;
      } else if (errorJson && Array.isArray(errorJson.detail)) {
        errorDetail = errorJson.detail
          .map((item: { msg?: string }) => item.msg || JSON.stringify(item))
          .join(", ");
      } else if (errorJson && errorJson.message) {
        errorDetail = errorJson.message;
      }
    } catch {
      // response wasn't JSON
    }

    throw new ApiClientError(response.status, errorDetail, {
      isTimeout: response.status === 504 || response.status === 408,
    });
  }

  return response.json() as Promise<T>;
}

export const apiClient = {
  /**
   * Fast backend health status check
   */
  async getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>("/health", { timeoutMs: 8_000 });
  },

  /**
   * Comprehensive backend, FAISS, memory, queue, and Ollama diagnostics
   */
  async getDiagnostics(
    testGeneration = false,
    model?: string
  ): Promise<DiagnosticsResponse> {
    const params = new URLSearchParams();
    if (testGeneration) params.set("test_generation", "true");
    if (model) params.set("model", model);
    const query = params.toString() ? `?${params.toString()}` : "";
    return request<DiagnosticsResponse>(`/api/diagnostics${query}`, {
      timeoutMs: testGeneration ? 55_000 : 12_000,
    });
  },

  /**
   * Live single-slot generation queue and host memory status
   */
  async getQueryStatus(): Promise<QueryQueueStatusResponse> {
    return request<QueryQueueStatusResponse>("/api/query/status", {
      timeoutMs: 5_000,
    });
  },

  /**
   * List all stored PDF documents with metadata
   */
  async listDocuments(): Promise<DocumentListResponse> {
    return request<DocumentListResponse>("/api/documents");
  },

  /**
   * Get vector store index diagnostics and chunk statistics
   */
  async getIndexStatus(): Promise<IndexStatusResponse> {
    return request<IndexStatusResponse>("/api/documents/index/status");
  },

  /**
   * Upload a PDF file to the backend
   */
  async uploadDocument(
    file: File,
    options: { signal?: AbortSignal; timeoutMs?: number } = {}
  ): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append("file", file);

    return request<UploadResponse>("/api/documents/upload", {
      method: "POST",
      body: formData,
      timeoutMs: options.timeoutMs ?? UPLOAD_TIMEOUT_MS,
      signal: options.signal,
    });
  },

  /**
   * Delete an uploaded document from storage and vector store
   */
  async deleteDocument(filename: string): Promise<DeleteResponse> {
    return request<DeleteResponse>(
      `/api/documents/${encodeURIComponent(filename)}`,
      {
        method: "DELETE",
      }
    );
  },

  /**
   * Process and chunk an uploaded PDF document
   */
  async processDocument(
    filename: string,
    chunkSize?: number,
    chunkOverlap?: number
  ): Promise<ProcessDocumentResponse> {
    const params = new URLSearchParams();
    if (chunkSize) params.set("chunk_size", chunkSize.toString());
    if (chunkOverlap) params.set("chunk_overlap", chunkOverlap.toString());

    const queryStr = params.toString() ? `?${params.toString()}` : "";
    return request<ProcessDocumentResponse>(
      `/api/documents/${encodeURIComponent(filename)}/process${queryStr}`,
      {
        method: "POST",
        timeoutMs: UPLOAD_TIMEOUT_MS,
      }
    );
  },

  /**
   * Index an uploaded PDF document into the FAISS vector store
   */
  async indexDocument(
    filename: string,
    chunkSize?: number,
    chunkOverlap?: number,
    batchSize?: number
  ): Promise<DocumentIndexResponse> {
    const params = new URLSearchParams();
    if (chunkSize) params.set("chunk_size", chunkSize.toString());
    if (chunkOverlap) params.set("chunk_overlap", chunkOverlap.toString());
    if (batchSize) params.set("batch_size", batchSize.toString());

    const queryStr = params.toString() ? `?${params.toString()}` : "";
    return request<DocumentIndexResponse>(
      `/api/documents/${encodeURIComponent(filename)}/index${queryStr}`,
      {
        method: "POST",
        timeoutMs: UPLOAD_TIMEOUT_MS,
      }
    );
  },

  /**
   * Semantic vector similarity search
   */
  async searchDocuments(
    query: string,
    topK = 5
  ): Promise<SearchResponse> {
    const payload: SearchRequest = {
      query,
      top_k: topK,
    };

    return request<SearchResponse>("/api/documents/search", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });
  },

  /**
   * Grounded RAG question answering query
   */
  async queryDocuments(
    question: string,
    topK = 3,
    options: { model?: string; signal?: AbortSignal; timeoutMs?: number } = {}
  ): Promise<QueryResponse> {
    const payload: QueryRequest = {
      question,
      top_k: topK,
      ...(options.model ? { model: options.model } : {}),
    };

    const isSlowFallbackModel = Boolean(
      options.model && options.model.toLowerCase().startsWith("qwen3:4b")
    );
    const defaultTimeout = isSlowFallbackModel
      ? SLOW_MODEL_QUERY_TIMEOUT_MS
      : QUERY_TIMEOUT_MS;

    return request<QueryResponse>("/api/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      timeoutMs: options.timeoutMs ?? defaultTimeout,
      signal: options.signal,
    });
  },
};
