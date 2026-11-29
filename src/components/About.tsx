/** "About this model": what runs, how it was measured, and the licence. */
export function About() {
  return (
    <details className="about">
      <summary>About this model, its accuracy and its licence</summary>
      <h4>What runs</h4>
      <p>
        AutoBolt runs <a href="https://huggingface.co/geolocal/StreetCLIP">StreetCLIP</a>, an image model trained on
        street-level photos, inside your browser with ONNX Runtime. A small geocell head on top of StreetCLIP scores 5,000
        areas of the world, built from the OSV-5M street-photo dataset, and the leads are the highest-scoring areas. The
        same model also scores 125 countries and six kinds of visual clue by comparing the photo with text descriptions.
        Nothing is sent to a server; the only downloads are the model files.
      </p>
      <h4>How accurate it is</h4>
      <p>
        We measured the app in a browser on 1,920 held-out test photos (240 from each of eight world regions, from the
        OSV-5M test set and MP16, at least 1 km from any training photo). With the compact model, half of the guesses
        were more than 477 km from the true location, 33.5% were within 200 km, and the top country was right for 57%.
        On 480 of those photos, the true location was within 200 km of the estimate or one of the five ranked leads 57% of the time. The
        more accurate model was measured on a 240-photo sample only, where its median error was 402 km against 498 km
        for the compact model. The best-matching city name was a worse guess than the geocell, with a median error of
        762 km, which is why AutoBolt does not lead with it.
      </p>
      <p>
        These figures describe ordinary outdoor street photos. Indoor scenes, close-ups, aerial views, screenshots and
        heavily edited images are outside what the model learned, and its leads for them mean little.
      </p>
      <h4>Licence</h4>
      <ul>
        <li>
          StreetCLIP is licensed{' '}
          <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a> (non-commercial use, with
          attribution to its authors, Haas, Alberti and Skreta).
        </li>
        <li>
          The geocell head is derived from{' '}
          <a href="https://huggingface.co/Daggerabuse/geoguessr-streetclip-geocells">Daggerabuse/geoguessr-streetclip-geocells</a>,
          also CC BY-NC 4.0, which was trained on OSV-5M data.
        </li>
        <li>
          The browser copies of the model are in{' '}
          <a href="https://huggingface.co/kolenyo/autobolt-models/tree/5db26d38877b1db399c73efcf2deb8158ae2700a">
            kolenyo/autobolt-models
          </a>
          , pinned to one commit, under the same non-commercial licence.
        </li>
        <li>
          Country borders are from Natural Earth through world-atlas (public domain). Clue tables are compiled from the
          open-source <a href="https://github.com/Oldcircle/geo-sleuth">geo-sleuth</a> project.
        </li>
      </ul>
      <p>
        Use is limited to non-commercial purposes. Whether a given use counts as non-commercial is for the lab to
        decide, not this page.
      </p>
    </details>
  );
}
