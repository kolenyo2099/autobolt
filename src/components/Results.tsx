import { useState } from 'react';
import type { Town } from '../engine/locate';
import { TESTED } from '../engine/models';
import type { World } from '../map/draw';
import { asText, km2, pct, saveNumbers, saveSheet, spot, type RecordInput } from '../utils/record';
import { AreaMap, TINTS } from './AreaMap';

interface Props {
  record: RecordInput;
  world: World;
  towns: Town[];
  photo: ImageBitmap;
  /** True while the photo is being read again: the numbers on screen are the old ones. */
  stale: boolean;
}

const geolocator = (lat: number, lng: number) => `../geolocator/#${lat.toFixed(2)},${lng.toFixed(2)}`;
const osm = (lat: number, lng: number) => `https://www.openstreetmap.org/#map=9/${lat.toFixed(2)}/${lng.toFixed(2)}`;

export function Results({ record, world, towns, photo, stale }: Props) {
  const { leads, gps, onlyName, clues, framing } = record;
  const tested = TESTED[leads.model];
  const { countries, places, areas } = leads;
  const [active, setActive] = useState<number | null>(null);
  const [allCountries, setAllCountries] = useState(false);
  const [copied, setCopied] = useState('');
  const [first, ...rest] = countries;
  const others = rest.filter((c) => c.share >= 0.05).slice(0, first.share >= 0.6 ? 2 : 3);
  const wide = areas.find((a) => a.of10 === 8)!;
  const changed = [onlyName && 'a country', clues.some((c) => c.active) && 'a clue', framing !== 'middle' && 'another framing'].filter(Boolean);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(asText(record));
      setCopied('Copied');
    } catch {
      setCopied('The browser did not allow copying');
    }
    setTimeout(() => setCopied(''), 2500);
  };

  return (
    <div className={stale ? 'stale' : undefined}>
      <h1 className="headline">
        {onlyName ? `Inside ${onlyName}` : first.share >= 0.6 ? 'Look first in ' : 'Look in '}
        {!onlyName && (
          <>
            <b>{first.name}</b> <span className="num">{pct(first.share)}</span>
            {others.map((c, i) => (
              <span key={c.code} className="also">
                {i === 0 && first.share >= 0.6 ? ', then ' : i === others.length - 1 && i > 0 ? ' or ' : ', '}
                {c.name} <span className="num">{pct(c.share)}</span>
              </span>
            ))}
          </>
        )}
      </h1>
      {wide.km2 > 6e6 && <p className="note">This photo tells the model little: the area that holds the true place 8 times in 10 covers {km2(wide.km2)}.</p>}
      {changed.length > 0 && <p className="note">You set {changed.join(' and ')}. The test was made without, so "of 10" is only a guide here.</p>}

      <section className="card" aria-labelledby="h-map">
        <div className="card-h">
          <h2 id="h-map">Search area</h2>
          <ul className="key">
            <li className="k-t">The true place was inside for</li>
            {areas.map((a, i) => (
              <li key={a.of10}>
                <span className="sw">{TINTS.slice(i).map((c) => <i key={c} style={{ background: c }} />)}</span>
                <b>{a.of10} of 10</b> test photos: {km2(a.km2)}
              </li>
            ))}
          </ul>
        </div>
        <AreaMap world={world} towns={towns} density={leads.density} areas={areas} places={places} active={active} onPick={setActive} gps={gps ?? null} />
      </section>

      <section className="card" aria-labelledby="h-places">
        <div className="card-h">
          <div>
            <h2 id="h-places">Places to check first</h2>
            <p className="sub">For {tested.five} of 100 test photos the true place was within 200 km of one of the five.</p>
          </div>
        </div>
        <ol className="leads">
          {places.map((p, i) => (
            <li key={`${p.lat},${p.lng}`} className={`lead${active === i ? ' on' : ''}`}>
              <button className="n" type="button" aria-label={`Show place ${i + 1} on the map`} onClick={() => setActive(i)}>{i + 1}</button>
              <div>
                <div className="t">{[p.region, p.country].filter(Boolean).join(', ')}</div>
                <div className="s">{p.near ? `near ${p.near}, ` : ''}around {spot(p.lat, p.lng)}</div>
              </div>
              <div className="w" title="Share of the model's weight within 150 km of here">{pct(p.share)}</div>
              <div className="links">
                <a className="lnk" href={geolocator(p.lat, p.lng)}>Open in Geolocator</a>
                <a className="lnk" href={osm(p.lat, p.lng)} target="_blank" rel="noopener noreferrer">OpenStreetMap</a>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="card" aria-labelledby="h-countries">
        <div className="card-h">
          <div>
            <h2 id="h-countries">Countries</h2>
            <p className="sub">The first one was right for {tested.country} of 100 test photos.</p>
          </div>
        </div>
        <div className="bd">
          {countries.slice(0, allCountries ? 25 : 6).filter((c, i) => i === 0 || c.share >= 0.005).map((c) => (
            <div key={c.code} className="bd-row">
              <span className="bd-lab"><span className="t">{c.name}</span></span>
              <span className="bd-track">
                <span className="bd-bar" style={{ width: `${Math.max(1, (c.share / first.share) * 80)}%` }} />
                <span className="bd-val">{pct(c.share)}</span>
              </span>
            </div>
          ))}
          {!allCountries && countries.filter((c) => c.share >= 0.005).length > 6 && (
            <button type="button" className="lnk" onClick={() => setAllCountries(true)}>Show more countries</button>
          )}
        </div>
      </section>

      <section className="card" aria-labelledby="h-save">
        <div className="card-h">
          <div>
            <h2 id="h-save">Save</h2>
            <p className="sub">Each file holds the numbers above, how they were made and how the tool was tested.</p>
          </div>
        </div>
        <div className="exp-btns">
          <button className="btn pri" type="button" onClick={() => void saveSheet(record, photo, world, towns)}>Picture sheet (PNG)</button>
          <button className="btn" type="button" onClick={() => void copy()}>{copied || 'Copy as text'}</button>
          <button className="btn" type="button" onClick={() => saveNumbers(record)}>Numbers (JSON)</button>
        </div>
      </section>
    </div>
  );
}
