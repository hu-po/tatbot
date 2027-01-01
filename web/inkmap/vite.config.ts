import { mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { defineConfig, searchForWorkspaceRoot, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { BODY_SPEC, MID_VERTEX_COUNT, buildSkin, vertexOfCorner } from "./src/core/body.ts";
import type { PoseRecord } from "./src/core/pose.ts";
import { poseFile, posePoints } from "./src/core/pose-file.ts";

const root = import.meta.dirname;
const LARGEST_FILE = 10e6;

function catalog(): { library: string; poses: Map<string, PoseRecord> } {
  const { pose_asset, poses } = JSON.parse(readFileSync(resolve(root, "../../config/inkmap/body-poses.json"), "utf8"));
  const records = Object.values(poses) as PoseRecord[];
  return { library: pose_asset.path, poses: new Map(records.map((pose) => [poseFile(pose.chunk_sha256), pose])) };
}

async function bodyVertices(): Promise<ArrayLike<number>> {
  const body = Uint8Array.from(readFileSync(resolve(root, "public", BODY_SPEC.path))).buffer;
  return vertexOfCorner(buildSkin((await new GLTFLoader().parseAsync(body, "")).scene).geometry);
}

/** The pose library as one small file per pose, in the development server and in the build. The public Space keeps
 * every version of every file, up to 1 GB: as one 95 MB file, each edited pose stored all the others again. */
function poseFiles(): Plugin {
  let out = "";
  const points = (library: Uint8Array, pose: PoseRecord, vertices: ArrayLike<number>) => new Uint8Array(
    posePoints(Uint8Array.from(library.subarray(pose.byte_offset, pose.byte_offset + pose.byte_length)).buffer, vertices, MID_VERTEX_COUNT),
  );
  return {
    name: "tatbot-pose-files",
    configResolved(config) { out = resolve(config.root, config.build.outDir); },
    configureServer(server) {
      const vertices = bodyVertices();
      server.middlewares.use((request, response, next) => {
        const path = (request.url ?? "").split("?")[0].slice(1);
        if (!path.startsWith("bodies/poses/")) return next();
        const { library, poses } = catalog();   // read again each time: a bake may have changed it
        const pose = poses.get(path);
        if (!pose) { response.statusCode = 404; return response.end(); }
        vertices.then((of) => {
          response.setHeader("content-type", "application/octet-stream");
          response.end(points(readFileSync(resolve(root, "public", library)), pose, of));
        }).catch(next);
      });
    },
    async writeBundle() {
      const { library, poses } = catalog();
      const [bytes, vertices] = [readFileSync(resolve(root, "public", library)), await bodyVertices()];
      mkdirSync(join(out, "bodies/poses"), { recursive: true });
      for (const [path, pose] of poses) writeFileSync(join(out, path), points(bytes, pose, vertices));
      rmSync(join(out, library));
      for (const name of readdirSync(out, { recursive: true, encoding: "utf8" })) {
        const { size } = statSync(join(out, name));
        if (size > LARGEST_FILE) {
          throw new Error(`${name} is ${(size / 1e6).toFixed(0)} MB, and the Space would store it again at every change: split it`);
        }
      }
    },
  };
}

// base "./" so the bundle serves from "/" on the Space and from any subpath elsewhere.
export default defineConfig({
  plugins: [react(), poseFiles()],
  base: "./",
  resolve: {
    dedupe: ["react", "react-dom", "three", "@react-three/drei"],
  },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1500,
  },
  server: {
    host: "127.0.0.1",
    port: 4180,
    fs: {
      allow: [searchForWorkspaceRoot(root), resolve(root, "../shared")],
    },
  },
});
