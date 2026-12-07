import { create } from "zustand";
import type {
  CameraPreset,
  ChatEntry,
  LiveState,
  PendingApproval,
  SceneFrame,
  ScenePlan,
} from "./types.ts";

export interface KioskStore {
  streamConnected: boolean;
  plan: ScenePlan | null;
  frame: SceneFrame | null;
  live: LiveState | null;
  model: string;
  pendingApprovals: PendingApproval[];
  chat: ChatEntry[];
  chatBusy: boolean;
  cameraPreset: CameraPreset;
  cameraRev: number;
  xray: boolean;
  showMarkers: boolean;
  showPath: boolean;
  showLimbContext: boolean;
  lightboxUrl: string | null;
  keyToast: string | null;

  setStreamConnected: (connected: boolean) => void;
  setPlan: (plan: ScenePlan) => void;
  setFrame: (frame: SceneFrame) => void;
  setLive: (live: LiveState | null, model?: string) => void;
  setApprovals: (items: PendingApproval[]) => void;
  addChat: (entry: ChatEntry) => void;
  updateChat: (id: string, fn: (entry: ChatEntry) => ChatEntry) => void;
  clearChat: () => void;
  setChatBusy: (busy: boolean) => void;
  selectCameraPreset: (preset: CameraPreset) => void;
  toggleLayer: (key: "xray" | "showMarkers" | "showPath" | "showLimbContext") => void;
  setLightboxUrl: (url: string | null) => void;
  setKeyToast: (msg: string | null) => void;
}

function nowTime(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

const INITIAL_GREETING: ChatEntry = {
  id: "boot-0",
  role: "bot",
  text: "tatbot control console ready.",
  tools: [],
  timestamp: nowTime(),
};

export const useKioskStore = create<KioskStore>((set) => ({
  streamConnected: false,
  plan: null,
  frame: null,
  live: null,
  model: "",
  pendingApprovals: [],
  chat: [INITIAL_GREETING],
  chatBusy: false,
  cameraPreset: "iso",
  cameraRev: 0,
  xray: false,
  showMarkers: true,
  showPath: true,
  showLimbContext: false,
  lightboxUrl: null,
  keyToast: null,

  setStreamConnected: (streamConnected) => set({ streamConnected }),
  setPlan: (plan) => set({ plan }),
  setFrame: (frame) => set({ frame }),
  setLive: (live, model) => set((s) => ({ live, model: model || s.model })),
  setApprovals: (pendingApprovals) => set({ pendingApprovals }),
  addChat: (entry) => set((s) => ({ chat: [...s.chat.slice(-80), entry] })),
  updateChat: (id, fn) => set((s) => ({ chat: s.chat.map((item) => (item.id === id ? fn(item) : item)) })),
  clearChat: () =>
    set({
      chat: [
        {
          id: `reset-${Date.now()}`,
          role: "bot",
          text: "session cleared. ready for next command.",
          tools: [],
          timestamp: nowTime(),
        },
      ],
    }),
  setChatBusy: (chatBusy) => set({ chatBusy }),
  selectCameraPreset: (cameraPreset) =>
    set((s) => ({
      cameraPreset,
      cameraRev: s.cameraRev + 1,
      showLimbContext: cameraPreset === "limb" ? true : s.showLimbContext,
    })),
  toggleLayer: (key) => set((s) => ({ [key]: !s[key] })),
  setLightboxUrl: (lightboxUrl) => set({ lightboxUrl }),
  setKeyToast: (keyToast) => set({ keyToast }),
}));

export function formatStamp(): string {
  return nowTime();
}
