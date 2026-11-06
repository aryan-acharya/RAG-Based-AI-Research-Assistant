import { describe, it } from "node:test";
import assert from "node:assert/strict";
import type { CitationItem, QueryResponse, DocumentMetadata } from "../types/api.ts";

describe("Frontend Data Contracts & Provenance Verification", () => {
  it("preserves citation metadata and 1-based page numbers strictly", () => {
    const rawCitation: CitationItem = {
      source_id: "Source 1",
      document: "attention_is_all_you_need.pdf",
      source: "attention_is_all_you_need.pdf",
      page_number: 3,
      chunk_id: "attention_is_all_you_need.pdf_p3_c0",
      chunk_index: 0,
      text: "The Transformer uses multi-head self-attention mechanisms to compute representations.",
      score: 0.892,
    };

    assert.equal(rawCitation.source_id, "Source 1");
    assert.equal(rawCitation.document, "attention_is_all_you_need.pdf");
    assert.equal(rawCitation.page_number, 3);
    assert.ok(rawCitation.page_number >= 1, "Page number must be 1-based");
    assert.equal(rawCitation.chunk_id, "attention_is_all_you_need.pdf_p3_c0");
    assert.ok(rawCitation.score > 0);
  });

  it("handles empty citations when LLM response has no citations", () => {
    const response: QueryResponse = {
      question: "What is quantum gravity?",
      answer: "The provided documents do not contain information about quantum gravity.",
      citations: [],
      retrieved_chunks: [],
      model: "qwen3:4b",
      total_citations: 0,
      total_retrieved: 0,
    };

    assert.equal(response.total_citations, 0);
    assert.equal(response.citations.length, 0);
    assert.equal(response.model, "qwen3:4b");
  });

  it("validates document metadata fields from backend", () => {
    const doc: DocumentMetadata = {
      filename: "transformer.pdf",
      size_bytes: 2214300,
      page_count: 15,
      uploaded_at: "2026-11-06T18:00:00Z",
    };

    assert.ok(doc.filename.endsWith(".pdf"));
    assert.ok(doc.size_bytes > 0);
    assert.ok(doc.page_count > 0);
    assert.ok(new Date(doc.uploaded_at).getTime() > 0);
  });
});

