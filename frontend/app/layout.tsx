import type { Metadata } from "next";
import "./style.css";

export const metadata: Metadata = {
  title: "Episode Reviewer · Foxelli",
  description: "Review a microdrama and inspect timecoded editorial findings.",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
