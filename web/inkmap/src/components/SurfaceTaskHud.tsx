import type { ReactNode } from "react";
import { RigQaBadge } from "../../../shared/studio-scene/RigQaBadge.tsx";
import type { SurfaceTaskEval, SurfaceTaskMode } from "../../../shared/studio-scene/surface-task.ts";
import { lookupSiteEmpirical } from "../core/site-setup.ts";
import { STUDIO_TASKS } from "../core/surface-task-hud.ts";

function Measure({ label, children }: { label: string; children: ReactNode }) {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

function TaskReadout({ result, preview, showQa }: { result: SurfaceTaskEval; preview: boolean; showQa: boolean }) {
  const { clear_zone: zone, curvature, coverage, task } = result;
  const empirical = lookupSiteEmpirical(result.setup);
  return (
    <>
      <div className="task-site">
        <strong>{result.setup.label}</strong>
        <span>{preview ? "Preview" : "Placement"} · {task.tool.kind === "point" ? "Needle point" : "Linear probe"}</span>
        <output className="task-grade" data-grade={result.overall_grade} aria-label="Surface feasibility and composite score">
          {result.overall_grade} <b>{result.composite_score}/100</b>
        </output>
      </div>
      <dl className="task-measures">
        <Measure label="Clear zone">{zone.clear_width_mm} × {zone.clear_height_mm} mm</Measure>
        <Measure label="Effective size">{zone.effective_width_mm} × {zone.effective_height_mm} mm</Measure>
        <Measure label="Margin (W × H)">{zone.margin_width_mm} × {zone.margin_height_mm} mm</Measure>
        <Measure label="Fit">{zone.fits ? "Within clear zone" : (
          <span className="task-warning" title="The effective size may overlap the constellation stickers.">Exceeds clear zone</span>
        )}</Measure>
        {curvature.applicable && <>
          <Measure label="Aligned rim gap">
            <span className={curvature.within_max_gap ? undefined : "task-warning"}>{curvature.aligned_gap_mm} mm</span>
            {curvature.max_gap_mm != null && <small> / {curvature.max_gap_mm} mm max</small>}
          </Measure>
          <Measure label="Aligned tilt">{curvature.aligned_tilt_deg}°</Measure>
          <Measure label="Alignment gain">{curvature.alignment_gain_mm} mm</Measure>
        </>}
        {coverage && <Measure label="Coverage">{coverage.estimated_passes} passes <small>· {coverage.swath_mm} mm swath</small></Measure>}
      </dl>
      {showQa && !preview && task.pose_override && task.pose_override !== result.setup.recommended_pose && (
        <p className="task-warning">Showing a generic rig. Select {result.setup.recommended_pose.replaceAll("-", " ")} for the site camera and tags.</p>
      )}
      {(empirical || showQa || !zone.fits) && <div className="task-rig-qa"><RigQaBadge entry={empirical} /></div>}
    </>
  );
}

export function SurfaceTaskHud({ mode, onMode, result, preview, showQa, children }: {
  mode: SurfaceTaskMode;
  onMode: (mode: SurfaceTaskMode) => void;
  result: SurfaceTaskEval | null;
  preview: boolean;
  showQa: boolean;
  children: ReactNode;
}) {
  return (
    <section className="task-hud" aria-label="Surface task and tool">
      <header className="task-controls">
        <h2>Surface task</h2>
        <div className="task-modes" role="group" aria-label="Task mode">
          {(Object.keys(STUDIO_TASKS) as SurfaceTaskMode[]).map(option => (
            <button type="button" key={option} aria-pressed={mode === option} onClick={() => onMode(option)}>
              {STUDIO_TASKS[option].label}
            </button>
          ))}
        </div>
        <div className="stage-actions">{children}</div>
      </header>
      {result
        ? <TaskReadout result={result} preview={preview} showQa={showQa} />
        : <p className="task-unavailable">No site setup is available for this placement.</p>}
    </section>
  );
}
