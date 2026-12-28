import { MODEL, TESTED, WORD_MODEL } from '../engine/models';

const mkm2 = (v: number) => `${(v / 1e6).toLocaleString('en', { maximumSignificantDigits: 2 })}`;

/** What runs, how it was tested, where it is weak, sources and licences. */
export function About() {
  return (
    <details className="about">
      <summary>How it works, how it was tested, and where it is weak</summary>
      <h3>How it works</h3>
      <p>
        An image model looks at the largest square in the middle of the photo and turns it into a list of numbers. AutoBolt
        compares that list with what it learned from photos whose places are known, and spreads 100% of its weight over the
        world. The shaded areas, the five places and the countries all come from that one spread. Nothing is uploaded, and
        the only downloads are the model and the page itself.
      </p>
      <h3>How it was tested</h3>
      <p>
        On {TESTED.small.photos.toLocaleString('en')} outdoor photos with known places. AutoBolt was not taught with these
        photos, nor, as far as we could check, with others by the same photographers or from the same drives. How much had to be shaded to hold the
        true place was set on {TESTED.small.calibrated.toLocaleString('en')} other photos. Countries in crisis are
        those that have seen a war, an occupation or an upheaval in recent years, such as Ukraine, Syria and Sudan.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Test photos</th><th>Number</th><th>First country right</th><th>First place off by (half were closer)</th><th>One of five within 200 km</th><th>Inside the “8 of 10” area</th><th>Size of that area (million km²)</th></tr>
          </thead>
          <tbody>
            {[{ ...TESTED.small, name: 'All outdoor photos' }, { ...TESTED.large, name: 'All, with the larger model' }, ...TESTED.small.groups].map((g, i) => (
              <tr key={i}><td>{g.name}</td><td>{g.photos.toLocaleString('en')}</td><td>{g.country}%</td><td>{g.median.toLocaleString('en')} km</td><td>{g.five}%</td><td>{g.held[1]}%</td><td>{mkm2(g.km2[1])}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <details>
        <summary>The countries in crisis, one by one</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr><th>Country</th><th>Test photos</th><th>First country right</th><th>First place off by (half were closer)</th><th>One of five within 200 km</th></tr>
            </thead>
            <tbody>
              {TESTED.crisis.map((c) => <tr key={c.name}><td>{c.name}</td><td>{c.photos.toLocaleString('en')}</td><td>{c.country}%</td><td>{c.median.toLocaleString('en')} km</td><td>{c.five}%</td></tr>)}
            </tbody>
          </table>
        </div>
      </details>
      <h3>Where it is weak</h3>
      <ul>
        {TESTED.few && <li>{TESTED.few}</li>}
        <li>It learned mostly from travel photos and from photos taken along roads. Indoor photos are much harder for it, as the table shows. Close-ups, aerial views, night scenes and screenshots were not tested.</li>
        <li>It has no idea when a photo was taken, and it does not read signs. Look for writing, plates and landmarks yourself.</li>
        <li>Crimea is counted as part of Ukraine.</li>
      </ul>
      <p>Please do not use AutoBolt to find out where a private person lives or has been.</p>
      <h3>Sources and licences</h3>
      <ul>
        <li>Image model: <a href={MODEL.about}>{MODEL.name}</a> by Haas, Alberti and Skreta, <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, so AutoBolt is for non-commercial use only. The part that reads your own words is another {WORD_MODEL.mb} MB.</li>
        <li>Areas: 5,000 come from <a href="https://huggingface.co/Daggerabuse/geoguessr-streetclip-geocells">geoguessr-streetclip-geocells</a> by Daggerabuse, CC BY-NC 4.0. The others were taught for AutoBolt.</li>
        <li>Photos it learned from and was tested on: MP-16, a part of <a href="https://www.multimediacommons.org/">YFCC100M</a> with Creative Commons photos from Flickr, and <a href="https://huggingface.co/datasets/osv5m/osv5m">OpenStreetView-5M</a>, from Mapillary, CC BY-SA 4.0. For countries in crisis it also learned from freely licensed photos on <a href="https://commons.wikimedia.org/">Wikimedia Commons</a>.</li>
        <li>Towns: <a href="https://www.geonames.org/">GeoNames</a>, CC BY 4.0. Borders and provinces: Natural Earth, public domain. Clue tables: <a href="https://github.com/Oldcircle/geo-sleuth">geo-sleuth</a>.</li>
      </ul>
    </details>
  );
}
