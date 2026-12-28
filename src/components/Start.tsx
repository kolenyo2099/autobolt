import { useEffect, useRef, useState } from 'react';
import { MODEL, TESTED } from '../engine/models';
import type { SamplePhoto } from '../engine/types';
import { About } from './About';

interface Props {
  onOpen: (file: Blob, name: string) => Promise<void>;
  error: string | null;
}

export function Start({ onOpen, error }: Props) {
  const file = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [samples, setSamples] = useState<SamplePhoto[]>([]);
  useEffect(() => {
    fetch('samples/manifest.json').then((r) => (r.ok ? r.json() : [])).then(setSamples).catch(() => {});
  }, []);
  const pick = (files: FileList | null) => {
    const f = files?.[0];
    if (f) void onOpen(f, f.name);
  };

  return (
    <main
      className="screen wrap"
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files); }}
    >
      <div className="imp">
        <div>
          <h1>Where in the world should I look?</h1>
          <p className="lede">
            Give AutoBolt a photo, and it shades the part of the world to search first and lists five places to check. Photos
            taken outdoors work best.
          </p>
          <div className={`drop${over ? ' over' : ''}`}>
            <button className="btn pri lg" type="button" onClick={() => file.current?.click()}>Choose a photo</button>
            <span className="hint">or drop it here, or paste it. The photo stays on this device.</span>
            <input ref={file} type="file" accept="image/*" hidden onChange={(e) => { pick(e.target.files); e.currentTarget.value = ''; }} />
          </div>
          {error && <p className="imp-msg err" role="alert">{error}</p>}
          <p className="hint" style={{ marginTop: 10 }}>The first photo downloads the model once ({MODEL.small.mb} MB).</p>
          <ul className="facts">
            <li><b>{TESTED.small.held[1]}%</b> of the time, the “8 of 10” area held the true place.</li>
            <li><b>{TESTED.small.country}%</b> of the time, the first country was the right one.</li>
            <li><b>{TESTED.small.median} km</b> is how far off the first place was for half of the photos. Use it to decide where to look, then confirm the place with other evidence.</li>
          </ul>
          <About />
        </div>
        <div className="imp-side">
          <p className="eyebrow">Or start with an example</p>
          <div className="sample own">
            <img src="samples/clinic.jpg" alt="" />
            <strong>A damaged children’s clinic</strong>
            <span>Where was it? Find out from what the tool says, and from the writing in the photo.</span>
            <div className="row"><a className="btn pri" href="../learn/?autobolt" target="_top">Learn it step by step</a></div>
            <span>
              Photo: <a href="https://commons.wikimedia.org/wiki/File:%D0%97%D1%80%D1%83%D0%B9%D0%BD%D0%BE%D0%B2%D0%B0%D0%BD%D0%B0_%D0%B4%D0%B8%D1%82%D1%8F%D1%87%D0%B0_%D0%BF%D0%BE%D0%BB%D1%96%D0%BA%D0%BB%D1%96%D0%BD%D1%96%D0%BA%D0%B0_%D1%83_%D0%A7%D0%B5%D1%80%D0%BD%D1%96%D0%B3%D0%BE%D0%B2%D1%96.jpg" target="_blank" rel="noopener">Star61</a>, CC BY-SA 4.0, made smaller
            </span>
          </div>
          <p className="eyebrow">Or try one of these</p>
          {samples.map((s) => (
            <button key={s.id} type="button" className="sample" onClick={() => void fetch(s.url).then((r) => r.blob()).then((b) => onOpen(b, s.title))}>
              <img src={s.url} alt="" loading="lazy" />
              <strong>{s.title}</strong>
              <span>{s.subtitle}</span>
            </button>
          ))}
        </div>
      </div>
    </main>
  );
}
