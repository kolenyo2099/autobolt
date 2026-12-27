import { useEffect, useRef, useState } from 'react';
import type { RoiRect } from '../engine/types';

interface Props {
  url: string;
  name: string;
  mirrored: boolean;
  drawing: boolean;
  roi: RoiRect;
  onRoiDone: (roi: RoiRect) => void;
}

/** The photo, with a box that can be drawn on it so that the model looks at one part only. */
export function PhotoStage({ url, name, mirrored, drawing, roi, onRoiDone }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const start = useRef<{ x: number; y: number } | null>(null);
  const [box, setBox] = useState(roi);
  useEffect(() => setBox(roi), [roi]);

  const boxTo = (e: React.PointerEvent): RoiRect => {
    const r = ref.current!.getBoundingClientRect();
    const clamp = (v: number) => Math.max(0, Math.min(1, v));
    const x1 = clamp((e.clientX - r.left) / r.width);
    const y1 = clamp((e.clientY - r.top) / r.height);
    const s = (start.current ??= { x: x1, y: y1 });
    const w = Math.max(0.08, Math.abs(x1 - s.x));
    const h = Math.max(0.08, Math.abs(y1 - s.y));
    return { x: Math.min(Math.min(s.x, x1), 1 - w), y: Math.min(Math.min(s.y, y1), 1 - h), w, h };
  };

  return (
    <div className={`stage${drawing ? ' drawing' : ''}`} ref={ref}>
      <img src={url} alt={`The photo ${name}`} style={mirrored ? { transform: 'scaleX(-1)' } : undefined} />
      {drawing && (
        <div
          className="roi-layer"
          title="Drag across the photo to draw a box"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            start.current = null;
            setBox(boxTo(e));
          }}
          onPointerMove={(e) => start.current && setBox(boxTo(e))}
          onPointerUp={(e) => {
            if (!start.current) return;
            const b = boxTo(e);
            start.current = null;
            setBox(b);
            onRoiDone(b);
          }}
          onPointerCancel={() => { start.current = null; setBox(roi); }}
        >
          <div className="roi-box" style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` }} />
        </div>
      )}
    </div>
  );
}
