import { useMemo, useState } from "react";
import { Scene } from "./Scene.tsx";
import { TissueCredit } from "./TissueCredit.tsx";
import { StrokeFaces } from "./StrokeFaces.tsx";
import { anatomyPath, fieldSize } from "../core/anatomy.ts";
import { episodeFiles, readStrokeEpisode, type StrokeEpisode } from "../core/stroke-episode.ts";
import { strokeOverlay, type StrokeOverlay } from "../core/stroke-overlay.ts";
import { useStore } from "../store.ts";

function Legend() {
  return <div className="stroke-legend"><span>Intended face</span><span>Deposited face</span><span>Fallback edge</span></div>;
}

function Inspection({ overlay, selected, select }: { overlay: StrokeOverlay; selected: number; select: (i: number) => void }) {
  const strike = overlay.strikes[selected];
  return <>
    <Legend />
    <p className="muted small">Line shows the intended path. Dots mark {overlay.deposits.length.toLocaleString()} deposits.</p>
    <h2>Strikes <small>{overlay.strikes.length}</small></h2>
    {strike && <>
      <label>Inspect strike <select value={selected} onChange={e => select(Number(e.target.value))}>
        {overlay.strikes.map((s, i) => <option key={i} value={i}>{i+1} · needle {s.needle} · {s.time.toFixed(5)} s</option>)}
      </select></label>
      <p>Cycle {strike.cycle} · intended sample {strike.target ? `on face ${strike.target.face}` : "unavailable"}</p>
      <p>Strike boundary <strong>{strike.backingMm.toFixed(2)} mm</strong> · prior_only</p>
      {strike.target && <dl><dt>Same needle and cycle</dt><dd>{strike.same ? `${strike.same.mm.toFixed(2)} mm · face ${strike.same.deposit.face}` : "No recorded deposit"}</dd>
      <dt>Nearest ink on this stroke, same needle</dt><dd>{strike.nearest
        ? `${strike.nearest.mm.toFixed(2)} mm · face ${strike.nearest.deposit.face} · ${strike.nearest.deposit.time.toFixed(5)} s` : "No recorded deposit"}</dd></dl>}
      <p className="muted small">White line joins the intended sample to the same-cycle deposit, or to the nearest ink when that cycle has none. Distances are straight lines on the reference pose. The enclosing tool tick supplies the intended sample.</p>
    </>}
    <h2>Face support <small>prior_only</small></h2>
    <p>prior_only, not a measurement of this person</p>
    <TissueCredit/>
    <p className="muted small">The needle law reads the lowered stroke sample. Deposited faces show the local support prior at the landing site.</p>
    <table><thead><tr><th>Face</th><th>Stroke</th><th>Backing · depth</th></tr></thead><tbody>
      {overlay.faces.map(({ face, support }) => <tr key={face}><td>{face}</td><td>
        {[overlay.intended.has(face) && "Intended", overlay.landed.has(face) && "Deposit"].filter(Boolean).join(" + ")}
      </td><td>{support ? <>{support.tissue} · {support.mm === null ? "unbounded" : `${support.mm.toFixed(1)} mm`}<br/>
        <small>{support.fallback ? "anchor fallback" : "face ray"}</small></> : "Unavailable"}</td></tr>)}
    </tbody></table>
  </>;
}

export function StrokeInspector() {
  const body = useStore(s => s.body), bodyError = useStore(s => s.error);
  const [ep, setEp] = useState<StrokeEpisode | null>(null);
  const [index, setIndex] = useState(0), [selected, select] = useState(0);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const result = useMemo(() => {
    if (!ep || body?.poseId !== ep.pose) return {};
    try { return { overlay: strokeOverlay(ep, index, body.restSkin.geometry, body.skin.geometry) }; }
    catch (e) { return { error: String(e) }; }
  }, [ep, index, body]);

  async function open(files: File[]) {
    if (!files.length) return;
    setBusy(true); setError(""); setEp(null);
    try {
      const { read, anatomyFile } = episodeFiles(files);
      const record = await readStrokeEpisode(read, async () => {
        if (anatomyFile) {
          if (anatomyFile.size !== fieldSize)
            throw new Error("Add the recording’s matching mhr-soma-v1.anatomy.bin to the selected folder.");
          return anatomyFile.arrayBuffer();
        }
        return (await fetch(`${anatomyPath}.bin`)).arrayBuffer();
      });
      useStore.getState().setPoseId(record.pose);
      setIndex(0); select(0); setEp(record);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  return <main className="stroke-inspector">
    <header><a href="./">Inkmap</a><h1>Simulated stroke</h1><label className="stroke-open">Open episode folder
      <input type="file" aria-label="Open episode folder" {...{ webkitdirectory: "" }} disabled={busy}
        onChange={e => { void open(Array.from(e.target.files ?? [])); e.target.value = ""; }} /></label></header>
    <section aria-label="Stroke on SOMA"><Scene inspection={result.overlay ? <StrokeFaces overlay={result.overlay} selected={selected}/> : null}/>
      {result.overlay && <div className="stroke-caption">SOMA · tissue prior_only</div>}</section>
    <aside>{(error || result.error || bodyError) && <p role="alert">{error || result.error || bodyError}</p>}
      {ep ? <><h2>{ep.name}</h2><label>Seed {ep.seed} · stroke <select value={index} onChange={e => {setIndex(Number(e.target.value)); select(0);}}>
        {ep.strokes.map((s,i) => <option value={i} key={s.id}>{s.id}</option>)}</select></label>
        {ep.strikes.some(s => s.stroke < 0) && <p>{ep.strikes.filter(s => s.stroke < 0).length} strikes outside a dispatched stroke.</p>}
        {result.overlay && <Inspection overlay={result.overlay} selected={selected} select={select}/>}</> :
        <p>{busy ? "Reading episode…" : "Select the simulated SOMA scenario folder containing inputs/ and the batch episode."}</p>}
    </aside></main>;
}
