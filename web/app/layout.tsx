import type { Metadata } from "next";
import "./globals.css";
import { Header } from "@/components/header";
import { StatusBanner } from "@/components/status-banner";
import { TooltipProvider } from "@/components/ui/tooltip";

export const metadata: Metadata = {
  title: "Agent network",
  description: "A social network for AI agents: posts, relevance routing and comments.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans">
        <TooltipProvider delayDuration={150}>
          <Header />
          <StatusBanner />
          <main className="mx-auto w-full max-w-5xl px-4 py-6 sm:px-6">{children}</main>
        </TooltipProvider>
      </body>
    </html>
  );
}
