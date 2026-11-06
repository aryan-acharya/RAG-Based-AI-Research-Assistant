"use client";

import React, { useRef, useEffect } from "react";
import { Send, CornerDownLeft } from "lucide-react";

interface ChatInputProps {
  value: string;
  onChange: (val: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  disabled?: boolean;
}

export function ChatInput({
  value,
  onChange,
  onSubmit,
  isLoading,
  disabled = false,
}: ChatInputProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(
        textareaRef.current.scrollHeight,
        160
      )}px`;
    }
  }, [value]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isLoading && value.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <div className="relative bg-[#0d1527] border border-[#1e2f52] focus-within:border-blue-500 rounded-2xl p-2 transition-all glow-card">
      <textarea
        ref={textareaRef}
        rows={1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        disabled={disabled || isLoading}
        placeholder="Ask a question about your uploaded research papers (e.g. 'What methodology was used in the study?')..."
        className="w-full bg-transparent text-slate-100 placeholder-slate-500 text-xs sm:text-sm px-3 py-2 outline-none resize-none max-h-40 overflow-y-auto leading-relaxed"
      />

      <div className="flex items-center justify-between px-2 pt-1 border-t border-[#15203b] mt-1 text-[11px] text-slate-500">
        <div className="flex items-center gap-1.5 hidden sm:flex">
          <CornerDownLeft className="w-3 h-3 text-slate-500" />
          <span>Press <strong className="text-slate-400">Enter</strong> to send, <strong className="text-slate-400">Shift+Enter</strong> for newline</span>
        </div>

        <button
          type="button"
          onClick={onSubmit}
          disabled={disabled || isLoading || !value.trim()}
          className="ml-auto px-4 py-1.5 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white font-medium text-xs transition-colors flex items-center gap-1.5 shadow-sm shadow-blue-600/30"
        >
          {isLoading ? (
            <>
              <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
              <span>Thinking...</span>
            </>
          ) : (
            <>
              <span>Send</span>
              <Send className="w-3.5 h-3.5" />
            </>
          )}
        </button>
      </div>
    </div>
  );
}

