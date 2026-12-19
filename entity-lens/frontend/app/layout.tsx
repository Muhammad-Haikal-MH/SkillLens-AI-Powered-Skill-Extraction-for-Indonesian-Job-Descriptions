import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SkillLens — Ekstraksi Skill dengan IndoBERT",
  description: "Ekstraksi hard skills, soft skills, dan teknologi dari deskripsi lowongan kerja Indonesia menggunakan IndoBERT NER.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
