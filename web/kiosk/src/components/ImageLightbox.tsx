import { useKioskStore } from "../store.ts";

export function ImageLightbox() {
  const url = useKioskStore((s) => s.lightboxUrl);
  const setLightboxUrl = useKioskStore((s) => s.setLightboxUrl);

  if (!url) return null;

  return (
    <div className="lightbox-backdrop" onClick={() => setLightboxUrl(null)} role="dialog" aria-modal="true">
      <div className="lightbox-inner" onClick={(e) => e.stopPropagation()}>
        <img src={url} alt="Expanded preview" />
        <button type="button" className="lightbox-close" onClick={() => setLightboxUrl(null)}>
          Close
        </button>
      </div>
    </div>
  );
}
