/**
 * TypeScript API contracts matching FastAPI backend schemas.
 */

export interface DocumentMetadata {
  filename: string;
  size_bytes: number;
  page_count: number;
  uploaded_at: string;
}

export interface DocumentListResponse {
  total_documents: number;
  documents: DocumentMetadata[];
}

export interface UploadResponse {
  message: string;
  document: DocumentMetadata;
}

export interface DeleteResponse {
  message: string;
  filename: string;
}

export interface ProcessDocumentResponse {
  filename: string;
  status: string;
  total_pages: number;
  total_characters: number;
  total_chunks: number;
  chunk_size: number;
  chunk_overlap: number;
  message: string;
}

export interface DocumentEmbedResponse {
  filename: string;
  status: string;
  total_pages: number;
  total_chunks: number;
  embedding_dimension: number;
  model_name: string;
  batch_size: number;
  message: string;
}

export interface DocumentIndexResponse {
  filename: string;
  status: string;
  total_pages: number;
  total_chunks: number;
  embedding_dimension: number;
  message: string;
}

export interface IndexStatusResponse {
  total_documents: number;
  total_chunks: number;
  embedding_dimension: number;
  indexed_documents: string[];
  document_chunk_counts: Record<string, number>;
}

export interface SearchRequest {
  query: string;
  top_k?: number;
}

export interface SearchResultItem {
  chunk_id: string;
  source: string;
  page_number: number;
  chunk_index: number;
  text: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  top_k: number;
  total_results: number;
  results: SearchResultItem[];
}

export interface CitationItem {
  source_id: string;
  document: string;
  source: string;
  page_number: number;
  chunk_id: string;
  chunk_index: number;
  text: string;
  score: number;
}

export interface QueryRequest {
  question: string;
  top_k?: number;
  model?: string;
}

export interface MemoryDiagnostics {
  total_ram_mb: number | null;
  available_ram_mb: number | null;
  used_ram_percent: number | null;
  process_rss_mb: number | null;
}

export interface GenerationQueueDiagnostics {
  max_concurrent_generations: number;
  active_generations: number;
  queued_requests: number;
  active_request_id: string | null;
  waiting_request_ids: string[];
  active_elapsed_ms: number | null;
}

export interface QueryQueueStatusResponse extends GenerationQueueDiagnostics {
  memory: MemoryDiagnostics;
}

export interface QueryResponse {
  question: string;
  answer: string;
  citations: CitationItem[];
  retrieved_chunks: CitationItem[];
  model: string;
  total_citations: number;
  total_retrieved: number;
  request_id?: string | null;
  processing_time_ms?: number | null;
  timings_ms?: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  application: string;
  version: string;
}

export interface OllamaDiagnostics {
  ollama_host: string;
  configured_model: string;
  ollama_reachable: boolean;
  model_installed: boolean;
  available_models: string[];
  generation_tested: boolean;
  generation_ok: boolean | null;
  generation_latency_ms: number | null;
  check_latency_ms: number;
  error: string | null;
}

export interface DiagnosticsResponse {
  backend_status: string;
  application: string;
  version: string;
  total_documents: number;
  total_chunks: number;
  embedding_model: string;
  embedding_dimension: number;
  chunk_size: number;
  chunk_overlap: number;
  ollama: OllamaDiagnostics;
  default_model?: string | null;
  default_top_k?: number | null;
  num_ctx?: number | null;
  num_predict?: number | null;
  keep_alive?: string | null;
  memory?: MemoryDiagnostics | null;
  generation_queue?: GenerationQueueDiagnostics | null;
}

export interface ApiError {
  detail: string;
  status?: number;
}
