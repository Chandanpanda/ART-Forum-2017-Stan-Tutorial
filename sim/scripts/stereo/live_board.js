// The live page of a camera nobody has calibrated, from the form to the first ranges, while check_live.py's Someone holds the board up.
//
//     node sim/scripts/stereo/live_board.js http://localhost:8000/ [DIR for screenshots]
//
// The last line it prints is JSON.  Needs playwright.
const { chromium, devices } = require('playwright');

(async () => {
  const [, , url, dir] = process.argv;
  const got = { errors: [], said: [], spill: [], blamed: [] };
  const browser = await chromium.launch();
  const context = await browser.newContext({ ...devices['iPhone 13'] });
  const page = await context.newPage();
  page.on('pageerror', (e) => got.errors.push(e.message));
  const shot = async (name) => dir && dir !== '-' && page.screenshot({ path: dir + '/' + name + '.png' });
  const spill = async () => got.spill.push(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth));
  await page.addInitScript(() => {
    window.heard = { aloud: [], beeps: 0 };
    const speak = speechSynthesis.speak.bind(speechSynthesis), tone = AudioContext.prototype.createOscillator;
    speechSynthesis.speak = (u) => { heard.aloud.push(u.text); speak(u); };
    AudioContext.prototype.createOscillator = function () { heard.beeps++; return tone.call(this); };
  });

  await page.goto(url);
  await page.waitForSelector('#ask', { timeout: 20000 });
  got.square = await page.inputValue('#square');
  await shot('board, asked for');
  await spill();
  await page.fill('#apart', 'about a metre');
  await page.tap('#ask .main');
  got.refused = await page.innerText('#wrong');
  await page.fill('#apart', '95');
  await page.tap('#ask .main');

  // every different thing it says, and a picture of the first of each in each of the three steps
  const seen = new Set();
  await page.waitForSelector('#show', { timeout: 20000 });
  for (const t0 = Date.now(); Date.now() - t0 < 70000;) {
    const now = await page.evaluate(() => document.querySelector('#show').offsetParent ? [document.querySelector('#step').textContent, document.querySelector('#do').textContent] : null);
    if (!now) break;
    if (!seen.has(now.join())) {
      seen.add(now.join());
      if (got.said.at(-1) !== now[1]) got.said.push(now[1]);
      await shot('board ' + String(seen.size).padStart(2, '0') + ', ' + (now[0].split(':')[0].replace(/ /g, '') || 'end') + ', ' + now[1]);
      await spill();
    }
    await page.waitForTimeout(40);
  }
  // it is back at the form, with why; and with why again, the second time
  for (const mm of ['850', '950']) {
    await page.waitForFunction((was) => { const e = document.querySelector('#wrong'); return e.offsetParent && e.textContent && e.textContent !== was; },
      got.blamed.at(-1) || '', { timeout: 20000 });
    got.blamed.push(await page.textContent('#wrong'));
    await shot('board, back at the form ' + got.blamed.length);
    await spill();
    await page.fill('#apart', mm);
    await page.tap('#ask .main');
  }
  await page.waitForSelector('#middle b', { timeout: 20000 });
  await page.waitForTimeout(500);
  got.middle = await page.innerText('#middle b');
  got.notes = await page.innerText('#notes');
  Object.assign(got, await page.evaluate(() => heard));
  await shot('board, done');
  await spill();
  await browser.close();
  console.log(JSON.stringify(got));
})().catch((e) => { console.error(e.message); process.exit(1); });
