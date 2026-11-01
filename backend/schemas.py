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

