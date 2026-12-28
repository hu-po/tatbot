/** Presentation state only: active page-frame outline and tissue depth overlay. */
import type { AnatomyField } from "./core/anatomy.ts";
import { create } from "zustand";
import { DEFAULT_TILE_ID, PAGE_FRAMES } from "./core/tiles.ts";

function loadTile(): string {
  try {
    const id = localStorage.getItem("inkmap.tile");
    if (id && PAGE_FRAMES.some((tile) => tile.id === id)) return id;
  } catch { /* no storage */ }
  return DEFAULT_TILE_ID;
}

export interface UiState {
  /** The page frame a design is judged against and outlined with. */
  tile: string;
  tissueOverlay: AnatomyField | null;
  setTissueOverlay: (field: AnatomyField | null) => void;
}

export const useUi = create<UiState>((set) => ({
  tile: loadTile(),
  tissueOverlay: null,
  setTissueOverlay: (tissueOverlay) => set({ tissueOverlay }),
}));
