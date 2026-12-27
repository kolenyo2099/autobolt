import tested from './tested.json';

const HUB = 'https://huggingface.co/kolenyo/autobolt-models/resolve/5db26d38877b1db399c73efcf2deb8158ae2700a';

/** The half of StreetCLIP that reads the photo. public/models/areas.bin was taught on the small file and tested on both. */
export const MODEL = {
  name: 'StreetCLIP',
  about: 'https://huggingface.co/geolocal/StreetCLIP',
  /** Pixels along one side of the square it looks at. */
  side: 336,
  small: { url: `${HUB}/vision_q4.onnx`, mb: 167 },
  large: { url: `${HUB}/vision_q8.onnx`, mb: 347 },
};

/** The other half reads words, for "Compare the photo with your own words". Loaded only when that is used. */
export const WORD_MODEL = { url: `${HUB}/text_q4.onnx`, mb: 96 };

/** Countries that do not fit a clue keep this part of their weight, because a clue can be misread. */
export const CLUE_FACTOR = 0.1;

/** Written by scripts/areas/calibrate.mjs; nothing here is typed in by hand. */
export const TESTED = tested;
