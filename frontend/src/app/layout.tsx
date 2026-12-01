import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Geo-Aware Multimodal AI | Plant Disease Prediction & Advisory",
  description:
    "Rice plant disease identification, geospatial weather suitability, historical outbreak tracking, and evidence-based farmer advisory.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen flex flex-col bg-white text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
