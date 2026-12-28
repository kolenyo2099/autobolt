/**
 * Records what the model makes of the photo in "Learn it step by step", so that nobody has to download it for the example.
 *
 *     node scripts/record_example.cjs <photo> [address of the built page]
 *
 * Runs the page itself in Chromium (Playwright), with ?learn and an empty record, looks at every part of the photo and
 * writes public/samples/known.json. Nothing in it is edited. To be done again when the model changes, but not when the
 * areas do: they are worked out from these numbers in the page. The areas must be there, the model is downloaded.
 */
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');

const [photo, address = 'http://localhost:4173/'] = process.argv.slice(2);
const OUT = path.join(__dirname, '../public/samples/known.json');
const WORDS = [['Ukraine', 'Kazakhstan']]; // the lines that the example compares

(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1366, height: 1000 } });
  if (process.env.HOOK) await require(path.resolve(process.env.HOOK))(context);
  await context.route('**/samples/known.json', (r) => r.fulfill({ json: { parts: {}, words: {} } }));
  await context.addInitScript(() => {
    const Own = window.Worker;
    window.heard = [];
    window.Worker = class extends Own {
      constructor(...a) {
        super(...a);
        this.addEventListener('message', ({ data }) => data.result && window.heard.push(data.result));
      }
    };
  });
  const page = await context.newPage();
  page.on('pageerror', (e) => { throw e; });
  await page.goto(`${address}?learn`);
  const idle = () => page.waitForFunction(() => document.querySelector('.headline') && !document.querySelector('.wait, .stale'), null, { timeout: 300_000 });
  const step = async (act) => { await act(); await page.waitForTimeout(300); await idle(); };
  for (const mirrored of [true, false]) {
    await page.click('.brand');
    await step(() => page.setInputFiles('input[type=file]', photo));
    await page.click('summary:has-text("Look at one part")');
    if (mirrored) await step(() => page.check('label:has-text("Mirror") input'));
    await step(() => page.click('button:has-text("Three parts")'));
    await step(() => page.click('button:has-text("A box")')); // the box in the middle
    for (const b of await page.locator('.edges button').all()) await step(() => b.click());
    await step(() => page.click('button:has-text("The middle")'));
  }
  await page.click('summary:has-text("own words")');
  const words = {};
  for (const lines of WORDS) {
    await page.fill('textarea', lines.join('\n'));
    const before = await page.evaluate(() => window.heard.length);
    await page.click('button:text-is("Compare")');
    await page.waitForFunction((n) => window.heard.length > n, before, { timeout: 300_000 });
    const key = await page.evaluate(() => window.heard.findLast((h) => h.key).key);
    words[[key, 'places', ...lines].join(' | ')] = await page.evaluate(() => window.heard.at(-1));
  }
  const heard = await page.evaluate(() => window.heard.filter((h) => h.picture).map((h) => [h.key, [...h.picture]]));
  const parts = Object.fromEntries(heard.map(([k, v]) => [k, Buffer.from(Float32Array.from(v).buffer).toString('base64')]));
  fs.writeFileSync(OUT, `${JSON.stringify({ parts, words }, null, 1)}\n`);
  console.log(`${Object.keys(parts).join('\n')}\n${JSON.stringify(words)}\n${OUT}: ${fs.statSync(OUT).size} bytes`);
  await browser.close();
})();
