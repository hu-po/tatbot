import { accessSync, constants } from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

function systemChrome() {
  for (const name of ["google-chrome", "chromium", "chromium-browser"]) {
    for (const dir of process.env.PATH.split(path.delimiter)) {
      const file = path.join(dir, name);
      try { accessSync(file, constants.X_OK); return file; } catch { /* Keep looking. */ }
    }
  }
}

export async function launchBrowser(executablePath) {
  const channel = process.env.INKMAP_CHROMIUM_CHANNEL;
  // Honour explicit choices, then use a system browser or Playwright's installed Chromium.
  try {
    return await chromium.launch({
      channel: executablePath ? undefined : channel,
      executablePath: executablePath ?? (channel ? undefined : systemChrome()),
      args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    });
  } catch (err) {
    if (/executable doesn't exist|distribution .* is not found/i.test(err.message)) {
      throw Object.assign(new Error("Chrome or Chromium unavailable (install Chrome or run playwright install chromium)", { cause: err }),
        { code: "BROWSER_MISSING" });
    }
    throw err;
  }
}
