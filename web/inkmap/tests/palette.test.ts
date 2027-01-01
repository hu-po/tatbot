import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import * as palette from "../../shared/palette.ts";

const read = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");
const css = read("../src/styles.css");
const cut = css.indexOf("\n}");
const [root, rules] = [css.slice(0, cut), css.slice(cut)];
const variable = (name: string) => root.match(new RegExp(`--${name}: ([^;]+);`))?.[1];

test("inkmap stylesheet and shared 3D palette agree", () => {
  assert.deepEqual(
    ["bg", "deep", "panel", "panel-elev", "fg", "reading", "muted", "dim", "accent", "accent-hi", "accent-ink", "ok", "ok-hi", "warn", "warn-hi", "bad", "bad-hi"].map(variable),
    [palette.BG, palette.DEEP, palette.SURFACE, palette.SURFACE_ELEVATED, palette.INK, palette.READING, palette.MUTED, palette.DIM,
      palette.PURPLE, palette.PURPLE_LIGHT, palette.DARK_INK, palette.MINT, palette.MINT_LIGHT, palette.AMBER, palette.AMBER_LIGHT, palette.RED, palette.RED_LIGHT],
  );
});

test("inkmap rules use only canonical palette tokens (plus white paper previews)", () => {
  const kept = new Set(["#fff"]);
  assert.deepEqual((rules.match(/#[0-9a-fA-F]{3,8}\b/g) ?? []).filter((colour) => !kept.has(colour)), []);
  assert.deepEqual([...rules.matchAll(/var\(--([a-z-]+)/g)].map((m) => m[1]).filter((name) => !variable(name)), []);
});

test("no rogue blue or cyan accents in inkmap source", () => {
  const blue = (hex: string) => {
    const [r, g, b] = hex.slice(1).match(/../g)!.map((part) => parseInt(part, 16));
    return b - r > 60 && b >= g - 20;
  };
  const found: string[] = [];
  for (const folder of ["../src/", "../src/components/"]) {
    for (const file of readdirSync(new URL(folder, import.meta.url)).filter((name) => /\.tsx?$/.test(name))) {
      for (const hex of read(folder + file).match(/#[0-9a-fA-F]{6}\b/g) ?? []) if (blue(hex)) found.push(`${file} ${hex}`);
    }
  }
  assert.deepEqual(found.filter((at) => at !== "tissue-colors.ts #79aabe"), []);
});
