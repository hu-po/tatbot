export type DrawingKey = "up" | "down" | "reset" | "dip" | "fewer_dips" | "enter";
export type SimMode = "drawing" | "depth_hold" | "paused" | "idle";
export type CameraPreset = "iso" | "top" | "slice" | "limb";
export type BackingClass = "unmapped" | "bone" | "tendon" | "muscle" | "fat";

export interface SiteAnchor {
  face: number;
  barycentric: [number, number, number];
  rotation_rad: number;
}

export interface SitePrior {
  backing: BackingClass;
  bone_depth_mm: number | null;
  dermis_mm: number;
  fat_mm: number;
  nerve_corridor: boolean;
  nerve_offset_x_mm: number;
  nerve_depth_mm: number | null;
}

export interface SitePreset {
  id: string;
  label: string;
  authority: "prior_only" | "practice_pad";
  radius_m: number;
  pose_id: string | null;
  anchor: SiteAnchor | null;
  prior: SitePrior;
}

export interface PageGrid {
  width_m: number;
  height_m: number;
  clear_width_m: number;
  clear_height_m: number;
  radius_m: number;
  grid_nx: number;
  grid_ny: number;
  heights_m: number[];
}

export interface PlannedStroke {
  op_id: string;
  kind: "stroke" | "dip";
  ink_id: string;
  rgb: [number, number, number];
  closed: boolean;
  points_m: [number, number][];
}

export interface NominalFiducial {
  id: number;
  family: string;
  size_m: number;
  center_m: [number, number, number];
  corners_m: [number, number, number][];
}

export interface ScenePlan {
  schema: string;
  version: number;
  source: "mock" | "live";
  run_id: string;
  design: string;
  site: SitePreset;
  available_sites: { id: string; label: string }[];
  page: PageGrid;
  strokes: PlannedStroke[];
  fiducials_nominal: NominalFiducial[];
}

export interface LiveFiducial {
  id: number;
  status: "used" | "rejected" | "occluded";
  residual_mm: number | null;
  center_m?: [number, number, number];
  corners_m?: [number, number, number][];
}

export interface SceneTelemetry {
  bus_connected: boolean;
  bus_error?: string | null;
  ros_stream_live: boolean;
  constellation_live: boolean;
  body_joints: number;
  head_tracked: boolean;
}

export interface TcpPose {
  pos_m: [number, number, number];
  surface_z_m: number;
  normal: [number, number, number];
  contact: boolean;
  depth_mm: number;
  speed_mms: number;
}

export interface TrimState {
  m: number;
  used_m: number;
  limit_m: number;
  held: boolean;
  hold: boolean;
  sample: [number, number] | null;
  dip_scale: number;
  note: string;
}

export interface DrawControlsState {
  active: boolean;
  can_trim: boolean;
  can_dip: boolean;
  can_continue: boolean;
  can_reset: boolean;
}

export interface SceneFrame {
  schema: string;
  plan_version: number;
  source: "mock" | "live";
  sim_mode: SimMode;
  t_s: number;
  phase: string;
  op_index: number;
  op_total: number;
  active_op_id: string;
  active_ink: string;
  arc_m: number;
  done_ops: string[];
  tcp: TcpPose | null;
  trail: [number, number, number, number][];
  fiducials: LiveFiducial[];
  trim: TrimState;
  controls: DrawControlsState;
  telemetry?: SceneTelemetry;
}

export interface ArmSafety {
  arm: string;
  stack_up: boolean;
  estop_ok: boolean;
  latched: boolean;
  latch_reason: string;
  controller_error: boolean;
  landed: boolean;
  held_over_skin_reason: string | null;
  stencil_visible: boolean;
  ready_to_draw: boolean;
  blockers: string[];
}

export interface TaskSnapshot {
  task_id: string | null;
  verb: string;
  status: string;
  design: string | null;
  rehearse: boolean;
  ops_done: number;
  ops_total: number | null;
  step: string | null;
  held_reason: string | null;
  not_landed_reason: string | null;
}

export interface LiveState {
  backend: "mock" | "real" | "sim2";
  profile: string;
  reachable: boolean;
  unreachable_reason: string | null;
  rig_asleep: boolean;
  arm: ArmSafety;
  active_draw: TaskSnapshot | null;
  active_calibrate: TaskSnapshot | null;
}

export interface PendingApproval {
  id: string;
  client?: string;
  action?: string;
  message: string;
  created_s?: number;
}

export interface ToolTrace {
  tool: string;
  arguments?: Record<string, unknown>;
  ok?: boolean;
  status?: string;
  pending?: boolean;
  snapshot_url?: string | null;
}

export interface ChatEntry {
  id: string;
  role: "user" | "bot" | "notice" | "error";
  text: string;
  pending?: boolean;
  tools: ToolTrace[];
  previewDesign?: string | null;
  snapshotUrl?: string | null;
  timestamp: string;
}

export interface FacePrior {
  mapped: boolean;
  backing: BackingClass;
  rayMm: number | null;
  nearestMm: number | null;
  boneLowConfidence: boolean;
  nerveDistanceMm: number | null;
  insideCorridor: boolean;
}
