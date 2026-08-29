import type { Metadata, Viewport } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import Sidebar from "@/components/Sidebar";
import { DatasetProvider } from "@/lib/dataset-context";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Disaster Intelligence",
  description: "Post-Disaster Satellite Damage Assessment Dashboard",
  appleWebApp: {
    capable: true,
    statusBarStyle: "default",
    title: "Disaster Intelligence",
  },
  formatDetection: {
    telephone: false,
  },
};

export const viewport: Viewport = {
  themeColor: "#000000",
  width: "device-width",
  initialScale: 1,
  maximumScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <DatasetProvider>
          <div className="layout">
            <Sidebar />
            <main className="main-content">
              {children}
            </main>
          </div>
        </DatasetProvider>
      </body>
    </html>
  );
}
