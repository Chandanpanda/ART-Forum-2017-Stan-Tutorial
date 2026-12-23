// sim/stereo/example.jpg: the live page on a phone, before and after walking, over `example`'s walk.
//
//     cd sim && python3 -m stereo.field example walk0
//     python3 -m stereo.field live --from walk0 --rig walk0/rig.json &
//     node scripts/stereo/draw_example.js http://localhost:8000/ stereo/example.jpg
//
// Needs playwright.  Walking writes over walk0/rig.json, so for a second picture draw a second walk.
const { chromium, devices } = require('playwright');

(async () => {
  const [, , url, out] = process.argv;
  const browser = await chromium.launch();
  const context = await browser.newContext({ ...devices['iPhone 13'], deviceScaleFactor: 2 });
  const page = await context.newPage();
  await page.goto(url);
  await page.waitForSelector('#middle b', { timeout: 20000 });
  const state = async () => (await (await context.request.get(url + 'look?after=0')).json()).walk;
  const before = await page.screenshot({ type: 'jpeg', quality: 90 });
  await page.click('#recalibrate');
  await page.click('#how button[value="yes"]');
  let walk;
  do {
    await page.waitForTimeout(500);
    walk = await state();
  } while (!['good', 'refused'].includes(walk.state));
  await page.waitForTimeout(3000);
  const after = await page.screenshot({ type: 'jpeg', quality: 90 });
  const { width, height } = page.viewportSize(), two = await browser.newPage({ viewport: { width: 2 * width + 24, height }, deviceScaleFactor: 1.5 });
  const img = (b) => `<img width="${width}" height="${height}" src="data:image/jpeg;base64,${b.toString('base64')}">`;
  await two.setContent(`<body style="margin:0;display:flex;gap:24px;background:#fff">${img(before)}${img(after)}`);
  await two.screenshot({ path: out, quality: 85 });
  console.log(walk);
  await browser.close();
})();
