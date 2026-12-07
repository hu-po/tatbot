import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const BODIES_DIR = path.resolve(__dirname, "../inkmap/public/bodies");

const MIME: Record<string, string> = {
  ".glb": "model/gltf-binary",
  ".bin": "application/octet-stream",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function sharedBodiesPlugin(): Plugin {
  return {
    name: "tatbot-shared-bodies",
    configureServer(server) {
      server.middlewares.use("/bodies", (req, res, next) => {
        const clean = decodeURIComponent((req.url || "/").split("?")[0]);
        const target = path.resolve(BODIES_DIR, `.${clean}`);
        if (!target.startsWith(BODIES_DIR) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
          next();
          return;
        }
        const ext = path.extname(target).toLowerCase();
        res.setHeader("Content-Type", MIME[ext] || "application/octet-stream");
        fs.createReadStream(target).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), sharedBodiesPlugin()],
  base: "./",
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 1600,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three", "@react-three/fiber", "@react-three/drei"],
          react: ["react", "react-dom", "zustand"],
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 4181,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
    },
  },
});
