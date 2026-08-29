"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  DatasetInfo, HARVEY_DATASET_ID, getActiveDatasetId, getDatasets, setActiveDatasetId,
} from "./api";

interface DatasetContextValue {
  datasetId: string;
  datasets: DatasetInfo[];
  datasetsLoaded: boolean;
  activeDataset: DatasetInfo | null;
  setDatasetId: (id: string) => void;
  refreshDatasets: () => Promise<DatasetInfo[]>;
}

const DatasetContext = createContext<DatasetContextValue | null>(null);

export function DatasetProvider({ children }: { children: React.ReactNode }) {
  const [datasetId, setDatasetIdState] = useState<string>(getActiveDatasetId());
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [datasetsLoaded, setDatasetsLoaded] = useState(false);

  const refreshDatasets = useCallback(async () => {
    try {
      const list = await getDatasets();
      setDatasets(list);
      return list;
    } catch {
      // Backend not reachable yet (e.g. still starting up) — leave whatever we had.
      return [];
    } finally {
      setDatasetsLoaded(true);
    }
  }, []);

  useEffect(() => {
    async function load() {
      await refreshDatasets();
    }
    load();
  }, [refreshDatasets]);

  const setDatasetId = useCallback((id: string) => {
    setActiveDatasetId(id);
    setDatasetIdState(id);
  }, []);

  const activeDataset = datasets.find((d) => d.id === datasetId) || null;

  return (
    <DatasetContext.Provider
      value={{ datasetId, datasets, datasetsLoaded, activeDataset, setDatasetId, refreshDatasets }}
    >
      {children}
    </DatasetContext.Provider>
  );
}

export function useDataset(): DatasetContextValue {
  const ctx = useContext(DatasetContext);
  if (!ctx) throw new Error("useDataset must be used within a DatasetProvider");
  return ctx;
}

export { HARVEY_DATASET_ID };
