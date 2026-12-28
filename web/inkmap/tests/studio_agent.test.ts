import test from "node:test";
import assert from "node:assert/strict";
import { extractSubject, routeStudioMessage } from "../src/core/studio-agent.ts";

test("routes create, edit, move, preview_skin, and decompose intents naturally", () => {
  const create = routeStudioMessage("a Scythian leaping stag on my inner right forearm", false);
  assert.equal(create.kind, "create");
  assert.equal(create.subject, "a Scythian leaping stag");
  assert.match(create.placementText, /inner right forearm/i);

  const edit = routeStudioMessage("swap the body to gold with red spirals", true);
  assert.equal(edit.kind, "edit");

  const move = routeStudioMessage("move it to my left shoulder", true);
  assert.equal(move.kind, "move");

  assert.equal(routeStudioMessage("show me how it looks on skin", true).kind, "preview_skin");
  assert.equal(routeStudioMessage("show robot ink layers", true).kind, "decompose");
  assert.equal(extractSubject("draw me a swallow on my left wrist"), "a swallow");
});
