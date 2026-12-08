"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Files,
  UploadCloud,
  MessageSquare,
  Settings,
  Sparkles,
  Activity,
  RefreshCw,
} from "lucide-react";
import { apiClient } from "@/lib/api";
import { HealthResponse } from "@/types/api";

const navItems = [
  {
    name: "Dashboard",
    href: "/dashboard",
    icon: LayoutDashboard,
    badge: null,
  },
  {
    name: "My Documents",
    href: "/documents",
    icon: Files,
    badge: null,
  },
  {
    name: "Upload PDF",
    href: "/upload",
    icon: UploadCloud,
    badge: null,
  },
  {
    name: "AI Research Chat",
    href: "/chat",
    icon: MessageSquare,
    badge: "Qwen3",
  },
  {
    name: "Settings",
    href: "/settings",
    icon: Settings,
    badge: null,
  },
];

interface SidebarProps {
  onCloseMobile?: () => void;
}

export function Sidebar({ onCloseMobile }: SidebarProps) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthStatus, setHealthStatus] = useState<"checking" | "online" | "offline">("checking");

  const checkHealth = async () => {
    try {
      setHealthStatus("checking");
      const res = await apiClient.getHealth();
      if (res && res.status === "healthy") {
        setHealth(res);
        setHealthStatus("online");
      } else {
        setHealthStatus("offline");
      }
    } catch {
      setHealthStatus("offline");
      setHealth(null);
    }
  };

  useEffect(() => {
    checkHealth();
    const interval = setInterval(() => {
      if (typeof document === "undefined" || !document.hidden) {
        checkHealth();
      }
    }, 60000);

    const onVisibilityChange = () => {
      if (!document.hidden) {
        checkHealth();
      }
    };

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    return () => {
      clearInterval(interval);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
    };
  }, []);

  return (
    <aside className="w-64 bg-[#0a0f1d] border-r border-[#15203b] flex flex-col h-screen select-none">
      {/* Brand & Logo */}
      <div className="h-16 flex items-center px-6 border-b border-[#15203b] gap-3">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 flex items-center justify-center shadow-md shadow-blue-500/20 text-white font-bold text-lg">
          <Sparkles className="w-5 h-5 text-blue-100" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-100 text-sm tracking-tight">
              AI Assistant
            </span>
            <span className="text-[10px] font-medium bg-blue-500/10 text-blue-400 border border-blue-500/20 px-1.5 py-0.5 rounded-full">
              RAG
            </span>
          </div>
          <p className="text-[11px] text-slate-400">PDF Research Engine</p>
        </div>
      </div>

      {/* Navigation Items */}
      <div className="flex-1 py-6 px-3 space-y-1 overflow-y-auto">
        <div className="px-3 pb-2 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
          Workspace
        </div>
        {navItems.map((item) => {
          const isActive =
            pathname === item.href ||
            (item.href !== "/dashboard" && pathname.startsWith(item.href));
          const Icon = item.icon;

          return (
            <Link
              key={item.href}
              href={item.href}
              onClick={onCloseMobile}
              className={`flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-all group ${
                isActive
                  ? "bg-blue-600/15 text-blue-400 border border-blue-500/30 font-semibold"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#111c34]/70"
              }`}
            >
              <div className="flex items-center gap-3">
                <Icon
                  className={`w-4 h-4 transition-colors ${
                    isActive
                      ? "text-blue-400"
                      : "text-slate-400 group-hover:text-slate-200"
                  }`}
                />
                <span>{item.name}</span>
              </div>
              {item.badge && (
                <span
                  className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${
                    isActive
                      ? "bg-blue-500/20 text-blue-300"
                      : "bg-[#16223d] text-slate-400 group-hover:text-slate-300"
                  }`}
                >
                  {item.badge}
                </span>
              )}
            </Link>
          );
        })}
      </div>

      {/* Backend Status Card */}
      <div className="p-3 border-t border-[#15203b]">
        <div className="p-3 rounded-lg bg-[#0d1527] border border-[#1e2f52] text-xs">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-slate-400 font-medium flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-slate-400" />
              FastAPI Engine
            </span>
            <button
              onClick={checkHealth}
              title="Refresh status"
              className="text-slate-400 hover:text-slate-200 transition-colors"
            >
              <RefreshCw
                className={`w-3 h-3 ${
                  healthStatus === "checking" ? "animate-spin text-blue-400" : ""
                }`}
              />
            </button>
          </div>

          <div className="flex items-center gap-2">
            <span className="relative flex h-2 w-2">
              {healthStatus === "online" && (
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              )}
              <span
                className={`relative inline-flex rounded-full h-2 w-2 ${
                  healthStatus === "online"
                    ? "bg-emerald-500"
                    : healthStatus === "checking"
                    ? "bg-amber-400"
                    : "bg-red-500"
                }`}
              ></span>
            </span>

            <span className="font-medium text-slate-300">
              {healthStatus === "online"
                ? "Backend Connected"
                : healthStatus === "checking"
                ? "Verifying Status..."
                : "Backend Offline"}
            </span>
          </div>

          {healthStatus === "online" && health && (
            <p className="mt-1 text-[11px] text-slate-400 truncate">
              v{health.version} • Ready
            </p>
          )}

          {healthStatus === "offline" && (
            <p className="mt-1 text-[10px] text-red-400/90 leading-tight">
              FastAPI not detected on :8000
            </p>
          )}
        </div>
      </div>
    </aside>
  );
}

