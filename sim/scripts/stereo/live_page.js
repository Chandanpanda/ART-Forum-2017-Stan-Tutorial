// The live page in a browser the size of a phone, touched as a phone is: for check_live.py, or by hand against a running one.
//
//     node sim/scripts/stereo/live_page.js http://localhost:8000/ [DIR for screenshots]
//
// The last line it prints is JSON.  Needs playwright.
const { chromium, devices } = require('playwright');

(async () => {
  const [, , url, dir] = process.argv;
  const got = { errors: [], pins: [], zoom: [], spill: [] };
  const browser = await chromium.launch();
  const context = await browser.newContext({ ...devices['iPhone 13'] });
  const page = await context.newPage();
  page.on('pageerror', (e) => got.errors.push(e.message));
  const shot = async (name) => dir && dir !== '-' && page.screenshot({ path: dir + '/' + name + '.png' });
  const pins = () => page.locator('#pins li').count();
  const spill = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

  await page.goto(url);
  await page.waitForSelector('#panel:not([hidden])', { timeout: 20000 });
  await page.waitForSelector('#middle b', { timeout: 20000 });
  got.middle = await page.innerText('#middle b');
  await shot('upright');

  // two touches, each where a dot is, so that there is something to hold on to; and one taken away
  const box = await page.locator('canvas').boundingBox();
  for (const want of [0.3, 0.7]) {
    const n = await pins();
    for (let i = 0; i < 12 && await pins() === n; i++) {
      const [x, y] = await page.evaluate(([want, i]) => {
        const all = now.dots.map(([u, v]) => onScreen(u, v)).filter(([x, y]) => y > 60 && y < canvas.clientHeight - 20);
        return all.sort((a, b) => Math.abs(a[0] - want * canvas.clientWidth) - Math.abs(b[0] - want * canvas.clientWidth))[i];
      }, [want, i]);
      await page.touchscreen.tap(box.x + x, box.y + y);
      await page.waitForTimeout(1000);
    }
    got.pins.push(await pins());
  }
  await shot('pins');
  await page.locator('#pins button').first().click();
  await page.waitForTimeout(700);
  got.pins.push(await pins());

  await page.click('#zoom button[value="4"]');
  await page.waitForTimeout(900);
  got.zoom = await page.locator('#zoom button[aria-pressed=true]').allInnerTexts();
  await shot('closer');
  await page.click('#zoom button[value="1"]');
  await page.waitForTimeout(500);

  // two fingers moving apart about a point: what is there stays there
  const cdp = await context.newCDPSession(page), cx = box.x + box.width * 0.6, cy = box.y + box.height * 0.45;
  const touch = (type, r) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: r === null ? [] : [{ x: cx - r, y: cy, id: 0 }, { x: cx + r, y: cy, id: 1 }] });
  const under = () => page.evaluate(([x, y]) => [...inCamera(x, y), view.w], [cx - box.x, cy - box.y]);
  const a = await under();
  await touch('touchStart', 30);
  for (let r = 34; r <= 70; r += 4) await touch('touchMove', r);
  await touch('touchEnd', null);
  const b = await under();
  got.pinch = a[2] / b[2];
  got.held = Math.hypot(a[0] - b[0], a[1] - b[1]) / b[2] * box.width;
  got.spill.push(await spill());

  await page.setViewportSize({ width: 844, height: 390 });
  await page.waitForTimeout(900);
  got.spill.push(await spill());
  await shot('on its side');
  await browser.close();
  console.log(JSON.stringify(got));
})().catch((e) => { console.error(e.message); process.exit(1); });
