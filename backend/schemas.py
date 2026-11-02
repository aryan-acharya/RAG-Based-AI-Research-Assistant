"""Pydantic schemas for the FastAPI backend."""

from typing import List
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata for an uploaded PDF document."""

    filename: str = Field(..., description="Name of the PDF file")
    size_bytes: int = Field(..., description="File size in bytes")
    page_count: int = Field(..., description="Total number of pages in the PDF")
    uploaded_at: str = Field(..., description="UTC ISO 8601 upload timestamp")


class DocumentListResponse(BaseModel):
    """Response schema for listing uploaded documents."""

    total_documents: int = Field(..., description="Total count of uploaded documents")
    documents: List[DocumentMetadata] = Field(
        default_factory=list, description="List of document metadata objects"
    )


class UploadResponse(BaseModel):
    """Response schema for successful document upload."""

    message: str = Field(..., description="Success message")
    document: DocumentMetadata = Field(..., description="Uploaded document metadata")


class DeleteResponse(BaseModel):
    """Response schema for document deletion."""

    message: str = Field(..., description="Success message")
    filename: str = Field(..., description="Name of the deleted file")


class ProcessDocumentResponse(BaseModel):
    """Response schema for document processing and chunking."""

    filename: str = Field(..., description="Name of the processed PDF file")
    status: str = Field(..., description="Processing status (e.g., 'processed')")
    total_pages: int = Field(..., description="Total number of pages in the PDF document")
    total_characters: int = Field(
        ..., description="Total number of characters extracted across all pages"
    )
    total_chunks: int = Field(..., description="Total number of generated text chunks")
    chunk_size: int = Field(..., description="Character size parameter used for chunking")
    chunk_overlap: int = Field(
        ..., description="Character overlap parameter used between chunks"
    )
    message: str = Field(..., description="Human-readable processing summary message")


class DocumentEmbedResponse(BaseModel):
    """Response schema for document embedding generation."""

    filename: str = Field(..., description="Name of the embedded PDF file")
    status: str = Field(..., description="Embedding generation status (e.g., 'embedded')")
    total_pages: int = Field(..., description="Total number of pages in the PDF document")
    total_chunks: int = Field(..., description="Total number of generated text chunks embedded")
    embedding_dimension: int = Field(..., description="Dimensionality of the vector embeddings")
    model_name: str = Field(..., description="Name of the Sentence Transformer model used")
    batch_size: int = Field(..., description="Batch size used for embedding forward passes")
    message: str = Field(..., description="Human-readable embedding summary message")



