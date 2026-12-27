import tested from './tested.json';

/**
 * The model that reads the photo. Provisional: the areas for one of the small SigLIP 2 models are being taught
 * (scripts/areas/teach.py); `url`, `mb`, `size` and public/models/areas.bin always change together.
 */
export const MODEL = {
  name: 'SigLIP 2 so400m',
  url: 'https://huggingface.co/onnx-community/siglip2-so400m-patch16-256-ONNX/resolve/7881d8f282cbd7cdeac1aca6bed493a36d58e713/onnx/vision_model_q4.onnx',
  about: 'https://huggingface.co/google/siglip2-so400m-patch16-256',
  licence: 'Apache 2.0',
  mb: 278,
  size: 256,
};

/** The model behind "Compare the photo with your own words", loaded only when that is used. */
export const LABEL_MODEL = {
  vision: 'https://huggingface.co/kolenyo/autobolt-models/resolve/5db26d38877b1db399c73efcf2deb8158ae2700a/vision_q4.onnx',
  text: 'https://huggingface.co/kolenyo/autobolt-models/resolve/5db26d38877b1db399c73efcf2deb8158ae2700a/text_q4.onnx',
  mb: 263,
  size: 336,
};

/** Countries that do not fit a clue keep this part of their weight, because a clue can be misread. */
export const CLUE_FACTOR = 0.1;

/** Written by scripts/areas/calibrate.mjs; nothing here is typed in by hand. */
export const TESTED = tested;
