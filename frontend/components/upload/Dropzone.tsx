"use client";

import React, { useRef, useState } from "react";
import { UploadCloud, AlertTriangle } from "lucide-react";
import { formatBytes } from "@/lib/utils";

const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25 MB backend limit

interface DropzoneProps {
  onFileSelect: (file: File) => void;
  disabled?: boolean;
}

export function Dropzone({ onFileSelect, disabled = false }: DropzoneProps) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const validateAndPass = (file: File) => {
    setValidationError(null);

    const isPdf =
      file.name.toLowerCase().endsWith(".pdf") ||
      file.type === "application/pdf";

    if (!isPdf) {
      setValidationError("Invalid file type: only PDF documents (.pdf) are permitted.");
      return;
    }

    if (file.size <= 0) {
      setValidationError("The selected file is empty (0 bytes).");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setValidationError(
        `File exceeds maximum limit of 25 MB (selected size: ${formatBytes(file.size)}).`
      );
      return;
    }

    onFileSelect(file);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (disabled) return;
    setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (disabled) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndPass(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndPass(e.target.files[0]);
      e.target.value = "";
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputRef.current?.click();
    }
  };

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label="Upload PDF research paper by dragging and dropping or browsing files"
        aria-disabled={disabled}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onKeyDown={handleKeyDown}
        onClick={() => !disabled && fileInputRef.current?.click()}
        className={`border-2 border-dashed rounded-2xl p-8 sm:p-12 text-center transition-all cursor-pointer relative overflow-hidden outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
          disabled
            ? "border-slate-800 bg-[#0a0f1d]/50 cursor-not-allowed opacity-60"
            : isDragOver
            ? "border-blue-500 bg-blue-500/10 scale-[1.01]"
            : "border-[#1e2f52] bg-[#0d1527] hover:border-blue-500/50 hover:bg-[#111c34]/60"
        }`}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept=".pdf,application/pdf"
          disabled={disabled}
          className="hidden"
          aria-hidden="true"
        />

        <div className="w-14 h-14 rounded-2xl bg-blue-600/15 border border-blue-500/30 flex items-center justify-center mx-auto mb-4 text-blue-400">
          <UploadCloud className="w-7 h-7" />
        </div>

        <h3 className="text-sm sm:text-base font-semibold text-slate-100">
          Drag and drop your PDF research paper here
        </h3>
        <p className="text-xs text-slate-400 mt-1.5 max-w-sm mx-auto">
          Or{" "}
          <span className="text-blue-400 font-medium underline underline-offset-2">
            browse files
          </span>{" "}
          from your computer
        </p>

        <div className="mt-4 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] text-slate-400 font-medium">
          <span>• Format: PDF (.pdf)</span>
          <span>• Max Size: 25 MB</span>
          <span>• PyMuPDF text parsing</span>
        </div>
      </div>

      {validationError && (
        <div
          role="alert"
          className="p-3 rounded-xl bg-red-950/40 border border-red-500/30 text-red-300 text-xs flex items-center gap-2"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-red-400" />
          <span>{validationError}</span>
        </div>
      )}
    </div>
  );
}
