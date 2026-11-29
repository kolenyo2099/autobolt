import { useRef, useState } from 'react';
import type { RoiRect } from '../engine/types';

interface PhotoStageProps {
  url: string;
  name: string;
  mirrored: boolean;
  drawing: boolean;
  roi: RoiRect;
  onChangeRoi: (roi: RoiRect) => void;
  onRoiDone: (roi: RoiRect) => void;
}

/** The photo, with a box the user can drag to focus the model on one part of it. */
export function PhotoStage({ url, name, mirrored, drawing, roi, onChangeRoi, onRoiDone }: PhotoStageProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);

  const at = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      y: Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    };
  };
  const boxFrom = (a: { x: number; y: number }, b: { x: number; y: number }): RoiRect => {
    const x = Math.min(a.x, b.x);
    const y = Math.min(a.y, b.y);
    return {
      x,
      y,
      w: Math.min(1 - x, Math.max(0.05, Math.abs(b.x - a.x))),
      h: Math.min(1 - y, Math.max(0.05, Math.abs(b.y - a.y))),
    };
  };

  return (
    <div className="stage" ref={ref}>
      <img src={url} alt={`The photo being analysed: ${name}`} style={mirrored ? { transform: 'scaleX(-1)' } : undefined} />
      {drawing && (
        <div
          className="roi-layer"
          title="Drag across the photo to draw a box"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            const p = at(e);
            setStart(p);
            onChangeRoi({ x: p.x, y: p.y, w: 0.05, h: 0.05 });
          }}
          onPointerMove={(e) => start && onChangeRoi(boxFrom(start, at(e)))}
          onPointerUp={(e) => {
            if (!start) return;
            const box = boxFrom(start, at(e));
            setStart(null);
            onRoiDone(box);
          }}
        >
          <div
            className="roi-box"
            style={{ left: `${roi.x * 100}%`, top: `${roi.y * 100}%`, width: `${roi.w * 100}%`, height: `${roi.h * 100}%` }}
          />
        </div>
      )}
    </div>
  );
}
