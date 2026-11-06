"use client";

import React from "react";
import { Menu } from "lucide-react";

interface HeaderProps {
  title?: string;
  subtitle?: string;
  onOpenMobileMenu: () => void;
  actions?: React.ReactNode;
}

export function Header({
  title,
  subtitle,
  onOpenMobileMenu,
  actions,
}: HeaderProps) {
  return (
    <header className="h-16 border-b border-[#15203b] bg-[#0a0f1d]/80 backdrop-blur-md px-6 flex items-center justify-between sticky top-0 z-20">
      <div className="flex items-center gap-4">
        {/* Mobile menu trigger */}
        <button
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="md:hidden p-2 rounded-lg bg-[#111c34] text-slate-300 hover:text-white border border-[#1e2f52]"
        >
          <Menu className="w-5 h-5" />
        </button>

        {/* Page Title & Subtitle */}
        {title && (
          <div>
            <h1 className="text-base font-semibold text-slate-100 tracking-tight flex items-center gap-2">
              {title}
            </h1>
            {subtitle && (
              <p className="text-xs text-slate-400 hidden sm:block">
                {subtitle}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Header Actions */}
      <div className="flex items-center gap-3">
        {actions}
      </div>
    </header>
  );
}

