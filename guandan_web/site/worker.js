// Runs the engine off the page's thread. app.js starts it as engine.js + this file in one blob.
let engine;
self.onmessage = async ({ data: { id, cmd, args } }) => {
  try {
    let out;
    if (cmd === 'start') engine = await loadEngine(args.wasm);
    else if (cmd === 'net') out = engine.addNet(args.name, new Uint8Array(args.data));
    else if (cmd === 'batch') out = args.map(([c, a]) => engine.call(c, a));
    else out = engine.call(cmd, args);
    self.postMessage({ id, out });
  } catch (e) {
    self.postMessage({ id, error: String(e.message || e) });
  }
};
