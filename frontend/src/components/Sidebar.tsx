"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useDataset } from "@/lib/dataset-context";
import Select from "@/components/Select";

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
  const router = useRouter();
  const { datasetId, datasets, datasetsLoaded, setDatasetId } = useDataset();

  return (
    <aside className="sidebar">
      <div style={{ marginBottom: 32 }}>
        <div className="font-semibold" style={{ fontSize: 16, letterSpacing: "-0.01em" }}>
          Damage Assessment
        </div>
        <div className="text-sm text-muted mt-1">Hurricane Harvey · Gulf Coast</div>
      </div>

      <div style={{ marginBottom: 32 }}>
        <div className="text-sm text-muted mb-1">Dataset</div>
        {!datasetsLoaded ? (
          <div className="text-sm text-faint">Loading…</div>
        ) : (
          <Select
            ariaLabel="Active dataset"
            value={datasetId}
            onChange={(id) => {
              setDatasetId(id);
              router.push("/");
            }}
            options={datasets.map((d) => ({
              value: d.id,
              label: d.name,
              hint: `${d.tile_count.toLocaleString()} tiles · ${d.zone_count} zones`,
            }))}
          />
        )}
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
