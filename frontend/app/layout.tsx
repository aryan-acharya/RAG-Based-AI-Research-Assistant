import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Research Assistant | Grounded RAG for PDF Documents",
  description:
    "Grounded AI research assistant for querying and analyzing academic PDFs with verified citations and provenance tracking.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased min-h-screen bg-[#070b14] text-slate-100 font-sans">
        {children}
      </body>
    </html>
  );
}
