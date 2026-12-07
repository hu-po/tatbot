import { useEffect, useMemo, useState } from "react";
import { BACKING, formatFaceShare, placementAnatomy, summarizePrior, type AnatomyField, type PriorSummary } from "../core/anatomy.ts";
import { TissueCredit } from "./TissueCredit.tsx";
import { backingColors, corridorColor } from "./tissue-colors.ts";
import { useUi } from "../ui.ts";

const depth = (d: PriorSummary["ray"], total: number) => d
  ? `${d.min.toFixed(1)} / ${Number(d.median.toFixed(2))} mm · ${d.count}/${total} faces`
  : "Unavailable on all faces";

export function useAnatomyField() {
  const [field, setField] = useState<AnatomyField | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let live = true;
    setError("");
    placementAnatomy(controller.signal).then(value => { if (live) setField(() => value); })
      .catch(err => { if (live) setError(err instanceof Error ? err.message : String(err)); });
    return () => { live = false; controller.abort(); };
  }, []);
  return { field, error };
}

export function PriorMetrics({ report }: { report: PriorSummary }) {
  return <>
    <dt>Backing</dt><dd>{BACKING.filter(name => report.backing[name] > 0)
      .map(name => <div key={name}>{name} · {formatFaceShare(report.backing[name], report.total)}</div>)}</dd>
    <dt>Bone ray<br/><small>min / median</small></dt><dd>{depth(report.ray, report.total)}</dd>
    <dt>Nearest bone<br/><small>min / median</small></dt><dd>{depth(report.nearest, report.total)}</dd>
    <dt>Nerve corridor</dt><dd>{report.nerveMapped
      ? `${formatFaceShare(report.corridor, report.total)} inside` : "Unmapped on all faces"}
      {report.nerveMapped > 0 && report.nerveMapped < report.total &&
        <div>{formatFaceShare(report.total - report.nerveMapped, report.total)} unmapped</div>}</dd>
    <dt>Low confidence</dt><dd>{report.total === report.unmapped ? "Unavailable on all faces" :
      <>{formatFaceShare(report.eitherLow, report.total)} flagged<br/><small>Bone {report.boneLow} · nerve corridor {report.nerveMapped ? report.corridor : "unmapped"}</small></>}</dd>
    <dt>Unmapped tissue</dt><dd>{formatFaceShare(report.unmapped, report.total)}</dd>
  </>;
}

export function TissuePanel({ faces }: { faces?: number[] }) {
  const { field, error } = useAnatomyField();
  const overlay = useUi(s => s.tissueOverlay);
  const setOverlay = useUi(s => s.setTissueOverlay);
  useEffect(() => () => setOverlay(null), [setOverlay]);
  const report = useMemo(() => field && faces?.length ? summarizePrior(field, faces) : null, [field, faces]);
  return <section className="tissue-panel" aria-label="Tissue prior summary">
    <p>prior_only, not a measurement of this person</p>
    {report ? <>
      <p className="muted small">{report.total} faces under the artwork crop box (including transparent areas, not inked pixels only). Each face counts once.</p>
      <dl className="fit-row"><PriorMetrics report={report}/></dl>
    </> : <p role="status">{error || (field ? "Placement footprint unavailable." : "Loading tissue field…")}</p>}
    {field && <label className="fit-check"><input type="checkbox" checked={Boolean(overlay)}
      onChange={event => setOverlay(event.target.checked ? field : null)} />Show backing on body</label>}
    {overlay && <div className="tissue-key" aria-label="Backing colors">
      {BACKING.map(name => <span key={name}><i style={{ background: backingColors[name] }}/>{name}</span>)}
      <span><i style={{ background: corridorColor, height: 2 }}/>nerve corridor edge</span>
    </div>}
    <TissueCredit/>
  </section>;
}
