import { LABEL_MODEL, MODEL, TESTED } from '../engine/models';

const mkm2 = (v: number) => `${(v / 1e6).toLocaleString('en', { maximumSignificantDigits: 2 })}`;

/** What runs, how it was tested, where it is weak, sources and licences. */
export function About() {
  return (
    <details className="about">
      <summary>How it works, how it was tested, and where it is weak</summary>
      <h3>How it works</h3>
      <p>
        An image model turns the photo into a list of numbers. AutoBolt compares that list with photos whose places are
        known and spreads 100% of its weight over the world. The shaded areas, the five places and the countries all come
        from that one spread. Nothing is uploaded; the only downloads are the model and the page itself.
      </p>
      <h3>How it was tested</h3>
      <p>
        On {TESTED.photos.toLocaleString('en')} photos with known places that the model had not learned from. How much had
        to be shaded to hold the true place was set on {TESTED.calibrated.toLocaleString('en')} other photos.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Test photos</th><th>Number</th><th>First country right</th><th>First place off by (half were closer)</th><th>One of five within 200 km</th><th>Inside the “8 of 10” area</th><th>Size of that area (million km²)</th></tr>
          </thead>
          <tbody>
            {[{ ...TESTED, name: 'All' }, ...TESTED.groups].map((g) => (
              <tr key={g.name}><td>{g.name}</td><td>{g.photos}</td><td>{g.country}%</td><td>{g.median.toLocaleString('en')} km</td><td>{g.five}%</td><td>{g.held[1]}%</td><td>{mkm2(g.km2[1])}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>Where it is weak</h3>
      <ul>
        {TESTED.few && <li>{TESTED.few}</li>}
        <li>It was tested on outdoor photos from streets and travel. Indoor photos, close-ups, aerial views, night scenes and screenshots were not tested.</li>
        <li>It has no idea when a photo was taken, and it does not read signs. Look for writing, plates and landmarks yourself.</li>
      </ul>
      <h3>Sources and licences</h3>
      <ul>
        <li>Image model: <a href={MODEL.about}>{MODEL.name}</a>, {MODEL.licence}.</li>
        <li>Word comparison: <a href="https://huggingface.co/geolocal/StreetCLIP">StreetCLIP</a> by Haas, Alberti and Skreta, <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, {LABEL_MODEL.mb} MB on first use. Non-commercial use only.</li>
        <li>Known photos: <a href="https://huggingface.co/datasets/osv5m/osv5m">OpenStreetView-5M</a>, from Mapillary, CC BY-SA 4.0.</li>
        <li>Towns: <a href="https://www.geonames.org/">GeoNames</a>, CC BY 4.0. Borders: Natural Earth, public domain. Clue tables: <a href="https://github.com/Oldcircle/geo-sleuth">geo-sleuth</a>.</li>
      </ul>
    </details>
  );
}
