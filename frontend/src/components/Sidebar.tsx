"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV_ITEMS = [
  { name: "Dashboard", href: "/" },
  { name: "Zones", href: "/zone" },
  { name: "Tile Analysis", href: "/tile" },
  { name: "Batch Assessment", href: "/batch" },
  { name: "Review Queue", href: "/review" },
  { name: "Situation Report", href: "/report" },
  { name: "Model Notes", href: "/notes" },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="sidebar">
      <div style={{ marginBottom: 48 }}>
        <div className="font-semibold" style={{ fontSize: 16, letterSpacing: "-0.01em" }}>
          Damage Assessment
        </div>
        <div className="text-sm text-muted mt-1">Hurricane Harvey · Gulf Coast</div>
      </div>

      <nav>
        {NAV_ITEMS.map((item) => {
          const isActive = pathname === item.href || (item.href !== "/" && pathname.startsWith(item.href));
          return (
            <Link key={item.href} href={item.href} className={`nav-item ${isActive ? "active" : ""}`}>
              {item.name}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
