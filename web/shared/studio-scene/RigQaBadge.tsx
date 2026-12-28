import { rigQaLabel, rigQaReasons, type RigQaEntry } from "./rig-qa.ts";

export function RigQaBadge({ entry }: { entry: RigQaEntry | null }) {
  if (!entry) return <span>No replayable rig evidence</span>;
  return (
    <details>
      <summary>{rigQaLabel(entry)}</summary>
      <div>{entry.fail_count} failed · {entry.refused_count} refused · {entry.incomplete_count} incomplete</div>
      {rigQaReasons(entry).map((reason) => <div key={reason}>{reason}</div>)}
      <div>Evidence <code style={{ overflowWrap: "anywhere" }}>{entry.evidence_id}</code></div>
    </details>
  );
}
