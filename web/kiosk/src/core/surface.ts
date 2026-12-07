import * as THREE from "three";
import type { PageGrid, SitePreset } from "../types.ts";

/** Bilinear evaluation of the live page height grid at page-local (x, y) metres. */
export function evalPatchHeight(page: PageGrid, x: number, y: number): number {
  const { width_m: w, height_m: h, grid_nx: nx, grid_ny: ny, heights_m: z } = page;
  if (!z.length || nx < 2 || ny < 2) return 0;
  const u = THREE.MathUtils.clamp((x + w / 2) / w, 0, 1) * (nx - 1);
  const v = THREE.MathUtils.clamp((y + h / 2) / h, 0, 1) * (ny - 1);
  const ix = Math.min(nx - 2, Math.floor(u));
  const iy = Math.min(ny - 2, Math.floor(v));
  const fx = u - ix;
  const fy = v - iy;
  const z00 = z[iy * nx + ix];
  const z10 = z[iy * nx + ix + 1];
  const z01 = z[(iy + 1) * nx + ix];
  const z11 = z[(iy + 1) * nx + ix + 1];
  return (z00 * (1 - fx) + z10 * fx) * (1 - fy) + (z01 * (1 - fx) + z11 * fx) * fy;
}

/** Finite-difference outward surface normal at page-local (x, y). */
export function evalPatchNormal(page: PageGrid, x: number, y: number): THREE.Vector3 {
  const eps = 0.0015;
  const dzdx = (evalPatchHeight(page, x + eps, y) - evalPatchHeight(page, x - eps, y)) / (2 * eps);
  const dzdy = (evalPatchHeight(page, x, y + eps) - evalPatchHeight(page, x, y - eps)) / (2 * eps);
  return new THREE.Vector3(-dzdx, -dzdy, 1).normalize();
}

export interface StrataBand {
  id: string;
  label: string;
  color: string;
  geometry: THREE.BufferGeometry;
  opacity: number;
}

export interface CutawayBundle {
  topSkin: THREE.BufferGeometry;
  bands: StrataBand[];
  clearBorder: THREE.BufferGeometry;
  gridLines: THREE.BufferGeometry;
  depthTicks: THREE.BufferGeometry;
  boneGeometry: THREE.BufferGeometry | null;
  marrowGeometry: THREE.BufferGeometry | null;
  nerveGeometry: THREE.BufferGeometry | null;
  slabDepthM: number;
}

/**
 * Build an extruded ribbon band along all 4 cutaway perimeter walls between `topDepthFn` and `botDepthFn`
 * (positive depths measured downward along -Z from the curved skin top).
 */
function buildPerimeterBand(
  page: PageGrid,
  topDepthFn: (x: number, y: number) => number,
  botDepthFn: (x: number, y: number) => number,
  steps = 28,
): THREE.BufferGeometry {
  const hw = page.width_m / 2;
  const hh = page.height_m / 2;
  // Walk perimeter CCW so outward wall normals face out of the tissue block.
  const perimeter: [number, number][] = [];
  for (let i = 0; i < steps; i++) perimeter.push([-hw + (2 * hw * i) / steps, -hh]);
  for (let i = 0; i < steps; i++) perimeter.push([hw, -hh + (2 * hh * i) / steps]);
  for (let i = 0; i < steps; i++) perimeter.push([hw - (2 * hw * i) / steps, hh]);
  for (let i = 0; i < steps; i++) perimeter.push([-hw, hh - (2 * hh * i) / steps]);
  perimeter.push([-hw, -hh]);

  const positions: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i < perimeter.length; i++) {
    const [x, y] = perimeter[i];
    const zSurf = evalPatchHeight(page, x, y);
    const zTop = zSurf - topDepthFn(x, y);
    const zBot = zSurf - Math.max(topDepthFn(x, y) + 0.0001, botDepthFn(x, y));
    positions.push(x, y, zTop, x, y, zBot);
    if (i < perimeter.length - 1) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function buildTopSurface(page: PageGrid, segs = 32): THREE.BufferGeometry {
  const w = page.width_m;
  const h = page.height_m;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let iy = 0; iy <= segs; iy++) {
    const v = iy / segs;
    const y = -h / 2 + h * v;
    for (let ix = 0; ix <= segs; ix++) {
      const u = ix / segs;
      const x = -w / 2 + w * u;
      positions.push(x, y, evalPatchHeight(page, x, y));
      uvs.push(u, v);
    }
  }
  const row = segs + 1;
  for (let iy = 0; iy < segs; iy++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iy * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function buildBottomCap(page: PageGrid, slabDepthM: number, segs = 16): THREE.BufferGeometry {
  const geo = buildTopSurface(page, segs);
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    pos.setZ(i, pos.getZ(i) - slabDepthM);
  }
  const idx = geo.getIndex();
  if (idx) {
    const arr = Array.from(idx.array);
    for (let i = 0; i < arr.length; i += 3) {
      const tmp = arr[i + 1];
      arr[i + 1] = arr[i + 2];
      arr[i + 2] = tmp;
    }
    geo.setIndex(arr);
  }
  geo.computeVertexNormals();
  return geo;
}

function buildClearBorder(page: PageGrid, samplesPerSide = 24): THREE.BufferGeometry {
  const hw = page.clear_width_m / 2;
  const hh = page.clear_height_m / 2;
  const lift = 0.00018;
  const pts: THREE.Vector3[] = [];
  const pushEdge = (x0: number, y0: number, x1: number, y1: number) => {
    for (let i = 0; i < samplesPerSide; i++) {
      const t = i / samplesPerSide;
      const x = x0 + (x1 - x0) * t;
      const y = y0 + (y1 - y0) * t;
      pts.push(new THREE.Vector3(x, y, evalPatchHeight(page, x, y) + lift));
    }
  };
  pushEdge(-hw, -hh, hw, -hh);
  pushEdge(hw, -hh, hw, hh);
  pushEdge(hw, hh, -hw, hh);
  pushEdge(-hw, hh, -hw, -hh);
  pts.push(new THREE.Vector3(-hw, -hh, evalPatchHeight(page, -hw, -hh) + lift));
  return new THREE.BufferGeometry().setFromPoints(pts);
}

function buildMillimeterGrid(page: PageGrid): THREE.BufferGeometry {
  const hw = page.clear_width_m / 2;
  const hh = page.clear_height_m / 2;
  const step = 0.01;
  const lift = 0.00012;
  const segs: number[] = [];
  const addCurve = (fn: (t: number) => [number, number]) => {
    const n = 20;
    for (let i = 0; i < n; i++) {
      const [x0, y0] = fn(i / n);
      const [x1, y1] = fn((i + 1) / n);
      segs.push(x0, y0, evalPatchHeight(page, x0, y0) + lift, x1, y1, evalPatchHeight(page, x1, y1) + lift);
    }
  };
  for (let x = -Math.floor(hw / step) * step; x <= hw + 1e-6; x += step) {
    addCurve((t) => [x, -hh + 2 * hh * t]);
  }
  for (let y = -Math.floor(hh / step) * step; y <= hh + 1e-6; y += step) {
    addCurve((t) => [-hw + 2 * hw * t, y]);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
  return geo;
}

function buildDepthTicks(page: PageGrid, slabDepthM: number): THREE.BufferGeometry {
  const hw = page.width_m / 2;
  const hh = page.height_m / 2;
  const segs: number[] = [];
  const depthsMm = [1, 2, 5, 10, 15, 20].filter((mm) => mm / 1000 < slabDepthM - 0.0005);
  for (const mm of depthsMm) {
    const d = mm / 1000;
    const z = evalPatchHeight(page, -hw, -hh) - d;
    segs.push(-hw - 0.0018, -hh, z, -hw, -hh, z);
    const zR = evalPatchHeight(page, hw, -hh) - d;
    segs.push(hw, -hh, zR, hw + 0.0018, -hh, zR);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
  return geo;
}

function buildSubsurfaceBone(
  page: PageGrid,
  site: SitePreset,
  slabDepthM: number,
): { bone: THREE.BufferGeometry; marrow: THREE.BufferGeometry | null } | null {
  const boneDepthMm = site.prior.bone_depth_mm;
  if (boneDepthMm === null) return null;
  const depthM = boneDepthMm / 1000;
  if (depthM >= slabDepthM - 0.002) return null;

  // Cranial / flat-bone sites (e.g. scalp) use a curved cortical plate following the skin contour.
  if (site.prior.backing === "bone") {
    const plate = buildTopSurface(page, 24);
    const pos = plate.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      pos.setZ(i, pos.getZ(i) - depthM);
    }
    plate.computeVertexNormals();
    return { bone: plate, marrow: null };
  }

  // Limb sites use a long-bone cylindrical shaft with inner cancellous marrow core.
  const radius = Math.min(0.0082, Math.max(0.0044, (slabDepthM - depthM) * 0.44));
  const length = page.height_m * 0.992;
  const zCenter = evalPatchHeight(page, 0, 0) - depthM - radius * 0.85;
  const bone = new THREE.CylinderGeometry(radius * 0.92, radius * 1.04, length, 24, 1, false);
  bone.translate(0, 0, zCenter);
  const marrow = new THREE.CylinderGeometry(radius * 0.52, radius * 0.58, length + 0.00025, 18, 1, false);
  marrow.translate(0, 0, zCenter);
  return { bone, marrow };
}

function buildNerveCorridor(page: PageGrid, site: SitePreset): THREE.BufferGeometry | null {
  if (!site.prior.nerve_corridor || site.prior.nerve_depth_mm === null) return null;
  const ox = site.prior.nerve_offset_x_mm / 1000;
  const depth = site.prior.nerve_depth_mm / 1000;
  const hh = page.height_m / 2;
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i <= 18; i++) {
    const t = i / 18;
    const y = -hh * 0.94 + hh * 1.88 * t;
    const x = ox + Math.sin(t * Math.PI * 1.6) * 0.0038;
    const z = evalPatchHeight(page, x, y) - depth;
    pts.push(new THREE.Vector3(x, y, z));
  }
  const curve = new THREE.CatmullRomCurve3(pts);
  return new THREE.TubeGeometry(curve, 36, 0.00135, 10, false);
}

/** Construct all anatomical cross-section cutaway meshes for the active skin patch. */
export function buildCutawayBundle(page: PageGrid, site: SitePreset): CutawayBundle {
  const isSilicone = site.authority === "practice_pad";
  const slabDepthM = isSilicone ? 0.0065 : 0.022;
  const topSkin = buildTopSurface(page, 32);
  const clearBorder = buildClearBorder(page);
  const gridLines = buildMillimeterGrid(page);
  const depthTicks = buildDepthTicks(page, slabDepthM);

  if (isSilicone) {
    const padWall = buildPerimeterBand(page, () => 0, () => slabDepthM);
    const padBot = buildBottomCap(page, slabDepthM);
    return {
      topSkin,
      bands: [
        { id: "silicone-wall", label: "Silicone Pad", color: "#b68e76", geometry: padWall, opacity: 0.92 },
        { id: "silicone-base", label: "Base", color: "#685549", geometry: padBot, opacity: 0.96 },
      ],
      clearBorder,
      gridLines,
      depthTicks,
      boneGeometry: null,
      marrowGeometry: null,
      nerveGeometry: null,
      slabDepthM,
    };
  }

  const epiD = 0.00045;
  const dermisD = epiD + site.prior.dermis_mm / 1000;
  const fatD = dermisD + site.prior.fat_mm / 1000;
  const ripple = (x: number, y: number) => 0.00045 * Math.sin(x * 110 + y * 65);
  const deepColor = site.prior.backing === "tendon" ? "#79aabe" : site.prior.backing === "bone" ? "#c9b389" : "#b2616e";
  const deepLabel = site.prior.backing === "tendon" ? "Tendon / Fascia" : "Muscle";

  const bands: StrataBand[] = [
    { id: "epidermis", label: "Epidermis", color: "#cfa184", geometry: buildPerimeterBand(page, () => 0, () => epiD), opacity: 0.98 },
    {
      id: "dermis",
      label: "Dermis (Ink Target)",
      color: "#d47d78",
      geometry: buildPerimeterBand(page, () => epiD, (x, y) => dermisD + ripple(x, y) * 0.4),
      opacity: 0.94,
    },
    {
      id: "subcutis",
      label: "Subcutaneous Fat",
      color: "#d6aa65",
      geometry: buildPerimeterBand(page, (x, y) => dermisD + ripple(x, y) * 0.4, (x, y) => fatD + ripple(x, y)),
      opacity: 0.9,
    },
    {
      id: "deep",
      label: deepLabel,
      color: deepColor,
      geometry: buildPerimeterBand(page, (x, y) => fatD + ripple(x, y), () => slabDepthM),
      opacity: 0.92,
    },
    { id: "bottom", label: "Deep Backing", color: "#3d2830", geometry: buildBottomCap(page, slabDepthM), opacity: 0.95 },
  ];

  const bonePair = buildSubsurfaceBone(page, site, slabDepthM);
  return {
    topSkin,
    bands,
    clearBorder,
    gridLines,
    depthTicks,
    boneGeometry: bonePair?.bone ?? null,
    marrowGeometry: bonePair?.marrow ?? null,
    nerveGeometry: buildNerveCorridor(page, site),
    slabDepthM,
  };
}

export function disposeCutawayBundle(bundle: CutawayBundle): void {
  bundle.topSkin.dispose();
  bundle.clearBorder.dispose();
  bundle.gridLines.dispose();
  bundle.depthTicks.dispose();
  bundle.boneGeometry?.dispose();
  bundle.marrowGeometry?.dispose();
  bundle.nerveGeometry?.dispose();
  for (const band of bundle.bands) band.geometry.dispose();
}
