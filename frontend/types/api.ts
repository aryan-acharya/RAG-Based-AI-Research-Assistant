/**
 * TypeScript API contracts matching FastAPI backend schemas exactly.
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
}

export interface QueryResponse {
  question: string;
  answer: string;
  citations: CitationItem[];
  retrieved_chunks: CitationItem[];
  model: string;
  total_citations: number;
  total_retrieved: number;
}

export interface HealthResponse {
  status: string;
  application: string;
  version: string;
}

export interface ApiError {
  detail: string;
  status?: number;
}

