// Talks to engine.wasm: JSON in, JSON out.
export async function loadEngine(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const x = instance.exports, enc = new TextEncoder(), dec = new TextDecoder();

  const put = (data) => {
    const at = x.alloc(data.length);
    new Uint8Array(x.memory.buffer, at, data.length).set(data);
    return at;
  };
  const take = (at) => {
    const n = new DataView(x.memory.buffer).getUint32(at, true);
    const out = JSON.parse(dec.decode(new Uint8Array(x.memory.buffer, at + 4, n)));
    x.release(at, n + 4);
    if (out.error) throw new Error(out.error);
    return out.ok;
  };
  return {
    call(cmd, args = {}) {
      const data = enc.encode(JSON.stringify({ cmd, ...args })), at = put(data);
      const out = x.call(at, data.length);
      x.release(at, data.length);
      return take(out);
    },
    addNet(name, data) {
      const id = enc.encode(name), a = put(id), b = put(data);
      const out = x.load(a, id.length, b, data.length);
      x.release(a, id.length);
      x.release(b, data.length);
      return take(out);
    },
  };
}
