import { SKIN_TONES } from "../core/defaults.ts";
import { useStore } from "../store.ts";

export function SkinTonePicker() {
  const skinTone = useStore((state) => state.skinTone);
  const setSkinTone = useStore((state) => state.setSkinTone);
  const isActive = (hex: string) => hex.toLowerCase() === skinTone.toLowerCase();
  return (
    <div className="tones" role="radiogroup" aria-label="skin tone">
      {SKIN_TONES.map((hex) => <button key={hex} type="button" role="radio" aria-checked={isActive(hex)} className={isActive(hex) ? "tone active" : "tone"} style={{ background: hex }} title={hex} onClick={() => setSkinTone(hex)} />)}
      <label className="tone custom" title="custom colour" style={{ background: skinTone }}>
        <input type="color" value={skinTone} onChange={(event) => setSkinTone(event.target.value)} aria-label="custom skin tone" />
        <span>+</span>
      </label>
    </div>
  );
}
