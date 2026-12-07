import { spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { stripVTControlCharacters } from "node:util";

const host = "127.0.0.1";
const scripts = ["sentence", "project", "editor", "layout", "placement-fixes", "art", "fit", "anatomy", "render", "stroke-episode", "tissue", "pose-replay"];

async function waitForServer(server, url) {
  let log = "";
  server.stdout.on("data", chunk => { log += chunk; });
  server.stderr.on("data", chunk => { log += chunk; });
  for (let attempt = 0; attempt < 120; attempt++) {
    if (server.exitCode !== null || server.signalCode) throw new Error(`Vite exited ${server.signalCode ?? server.exitCode}\n${log}`);
    try {
      const response = await fetch(url);
      // HTTP alone may belong to somebody else's process on an occupied port.
      if (response.ok && stripVTControlCharacters(log).includes(url)) return;
    } catch { /* starting */ }
    await new Promise(resolve => setTimeout(resolve, 250));
  }
  throw new Error(`Vite did not start\n${log}`);
}

async function runMode(mode) {
  const production = mode === "production";
  const port = production ? 4183 : 4181;
  const url = `http://${host}:${port}/`;
  const env = { ...process.env };
  if (env.INKMAP_E2E_EVIDENCE) env.INKMAP_E2E_EVIDENCE = join(env.INKMAP_E2E_EVIDENCE, mode);
  const server = spawn(process.execPath, ["node_modules/vite/bin/vite.js", ...(production ? ["preview"] : []), "--host", host, "--port", String(port), "--strictPort"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  try {
    await once(server, "spawn");
    await waitForServer(server, url);
    for (const script of scripts) {
      try {
        const test = spawn(process.execPath, ["--experimental-strip-types", `tests/e2e/${script}.mjs`, url], { stdio: "inherit", env });
        const [code, signal] = await once(test, "close");
        if (code !== 0) failures.push(`${mode}/${script} (${signal ?? `exit ${code}`})`);
      } catch (error) {
        failures.push(`${mode}/${script} (${error.message})`);
      }
    }
  } catch (error) {
    failures.push(`${mode} server (${error.message})`);
  } finally {
    if (server.pid && server.exitCode === null && !server.signalCode) {
      const closed = once(server, "close");
      server.kill("SIGTERM");
      const timeout = setTimeout(() => server.kill("SIGKILL"), 2000);
      try { await closed; } finally { clearTimeout(timeout); }
    }
  }
}

const failures = [];
const productionOnly = process.argv.includes("--production");
if (!productionOnly) await runMode("development");
// npm run check builds first and chains the two modes with &&. On a dev
// failure it cannot reach the production command, so exercise the built app here.
const builtAfterFailure = failures.length > 0 && existsSync("dist/index.html");
if (productionOnly || process.argv.includes("--both") || builtAfterFailure) {
  await runMode("production");
}
if (failures.length) {
  console.error(`Failed browser checks:\n${failures.map(failure => `  ${failure}`).join("\n")}`);
  process.exitCode = 1;
}
