/**
 * FastAPI Backend API Client for RAG-Based AI Research Assistant.
 * Handles network requests, error translation, and response typed parsing.
 */

import type {
  DeleteResponse,
  DocumentIndexResponse,
  DocumentListResponse,
  HealthResponse,
  IndexStatusResponse,
  ProcessDocumentResponse,
  QueryRequest,
  QueryResponse,
  SearchRequest,
  SearchResponse,
  UploadResponse,
} from "../types/api.ts";

export class ApiClientError extends Error {
  public status: number;
  public detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiClientError";
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Returns the resolved backend API base URL.
 * In browser: uses NEXT_PUBLIC_BACKEND_URL or falls back to Next.js rewrite /backend-api proxy.
 * In server-side: uses process.env.BACKEND_URL or NEXT_PUBLIC_BACKEND_URL.
 */
export function getApiBaseUrl(): string {
  // If explicitly configured, use it
  if (process.env.NEXT_PUBLIC_BACKEND_URL) {
    return process.env.NEXT_PUBLIC_BACKEND_URL.replace(/\/$/, "");
  }

  // In browser runtime, use Next.js internal proxy route to eliminate CORS issues
  if (typeof window !== "undefined") {
    return "/backend-api";
  }

  // In Node.js server runtime
  return "http://127.0.0.1:8000";
}

async function request<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${endpoint.startsWith("/") ? endpoint : `/${endpoint}`}`;

  const headers = new Headers(options.headers || {});
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers,
    });
  } catch (err: unknown) {
    const message =
      err instanceof Error ? err.message : "Network connection failure";
    throw new ApiClientError(
      0,
      `Failed to connect to backend server at ${baseUrl}. Ensure FastAPI is running on port 8000. (${message})`
    );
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

    throw new ApiClientError(response.status, errorDetail);
  }

  return response.json() as Promise<T>;
}

export const apiClient = {
  /**
   * Health status check
   */
  async getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>("/health");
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
  async uploadDocument(file: File): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append("file", file);

    const baseUrl = getApiBaseUrl();
    const url = `${baseUrl}/api/documents/upload`;

    let response: Response;
    try {
      response = await fetch(url, {
        method: "POST",
        body: formData,
      });
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Network error";
      throw new ApiClientError(
        0,
        `Upload failed: could not connect to backend. (${msg})`
      );
    }

    if (!response.ok) {
      let detail = `Upload failed with status ${response.status}`;
      try {
        const errorJson = await response.json();
        if (errorJson?.detail) {
          detail = errorJson.detail;
        }
      } catch {
        // Fallback detail
      }
      throw new ApiClientError(response.status, detail);
    }

    return response.json() as Promise<UploadResponse>;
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
    topK = 5
  ): Promise<QueryResponse> {
    const payload: QueryRequest = {
      question,
      top_k: topK,
    };

    return request<QueryResponse>("/api/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });
  },
};

