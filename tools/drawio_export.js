// node drawio_export.js WEBAPP PX_PER_MM FILE.drawio ...  -> FILE.pdf, drawn by draw.io's own viewer code (see drawio.py)
const { chromium } = require('playwright');
const fs = require('fs');

(async () => {
  const [, , web, pxPerMm, ...files] = process.argv;
  const browser = await chromium.launch();
  for (const file of files) {
    const page = await browser.newPage();
    page.on('pageerror', (e) => { console.error(file, e.message); process.exitCode = 1; });
    await page.setContent('<html><body style="margin:0"><div id="graph"></div></body></html>');
    await page.evaluate(() => { window.mxLoadResources = false; window.mxLoadStylesheets = false; });
    await page.addScriptTag({ path: `${web}/js/viewer-static.min.js` });
    const [w, h] = await page.evaluate((xml) => {
      const doc = mxUtils.parseXml(xml);
      const plain = doc.getElementsByTagName('mxGraphModel')[0];
      const model = plain || mxUtils.parseXml(Graph.decompress(mxUtils.trim(  // files saved with compression
        mxUtils.getTextContent(doc.getElementsByTagName('diagram')[0])))).documentElement;
      const w = +model.getAttribute('pageWidth'), h = +model.getAttribute('pageHeight');
      const box = document.getElementById('graph');
      const graph = new Graph(box);
      graph.setEnabled(false);
      new mxCodec(model.ownerDocument).decode(model, graph.getModel());
      const size = { width: `${w}px`, height: `${h}px`, minWidth: '0', minHeight: '0' };
      Object.assign(box.style, size, { position: 'relative', overflow: 'hidden' });
      Object.assign(box.querySelector('svg').style, size);
      return [w, h];
    }, fs.readFileSync(file, 'utf8'));
    await page.evaluate(() => Promise.all([...document.querySelectorAll('image')].map((i) => i.decode && i.decode().catch(() => {}))));
    const mm = 96 / 25.4;
    await page.pdf({ path: file.replace(/\.drawio$/, '.pdf'), width: `${w / pxPerMm}mm`, height: `${h / pxPerMm}mm`,
      scale: mm / pxPerMm, printBackground: true, pageRanges: '1' });
    await page.close();
  }
  await browser.close();
})();
