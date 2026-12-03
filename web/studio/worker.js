const decoder = new TextDecoder();
const encoder = new TextEncoder();
let modulePromise = null;

async function loadModule(wasmUrl) {
  const res = await fetch(wasmUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${wasmUrl} (${res.status})`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fallback for static servers without application/wasm MIME type.
    }
  }
  const bytes = await res.arrayBuffer();
  return WebAssembly.compile(bytes);
}

function getModule(wasmUrl) {
  if (!modulePromise) {
    modulePromise = loadModule(wasmUrl || "rustorizer.wasm");
  }
  return modulePromise;
}

function instantiate(mod) {
  let memory;
  let stderr = "";
  const view = () => new DataView(memory.buffer);
  const instance = new WebAssembly.Instance(mod, {
    wasi_snapshot_preview1: {
      clock_time_get: (_clock, _precision, out) => {
        view().setBigUint64(out, BigInt(Math.round(performance.now() * 1e6)), true);
        return 0;
      },
      random_get: (ptr, len) => {
        crypto.getRandomValues(new Uint8Array(memory.buffer, ptr, len));
        return 0;
      },
      environ_sizes_get: (count, size) => {
        view().setUint32(count, 0, true);
        view().setUint32(size, 0, true);
        return 0;
      },
      environ_get: () => 0,
      fd_write: (_fd, iovs, iovsLen, written) => {
        let total = 0;
        for (let i = 0; i < iovsLen; i++) {
          const ptr = view().getUint32(iovs + i * 8, true);
          const len = view().getUint32(iovs + i * 8 + 4, true);
          stderr += decoder.decode(new Uint8Array(memory.buffer, ptr, len));
          total += len;
        }
        view().setUint32(written, total, true);
        return 0;
      },
      sched_yield: () => 0,
      proc_exit: (code) => {
        throw new Error(`WASI exit ${code}`);
      },
    },
  });
  memory = instance.exports.memory;
  return { exports: instance.exports, memory, stderr: () => stderr.trim() };
}

async function execWasm(fnName, imageBytes, jsonPayload, wasmUrl) {
  const mod = await getModule(wasmUrl);
  const { exports, memory, stderr } = instantiate(mod);
  const put = (u8) => {
    const ptr = exports.alloc(u8.length);
    new Uint8Array(memory.buffer, ptr, u8.length).set(u8);
    return ptr;
  };
  const payload = jsonPayload ? encoder.encode(JSON.stringify(jsonPayload)) : new Uint8Array(0);
  const imgPtr = put(imageBytes);
  const argPtr = payload.length ? put(payload) : 0;
  let code;
  try {
    code = exports[fnName](imgPtr, imageBytes.length, argPtr, payload.length);
  } catch (err) {
    throw new Error(stderr() || (err instanceof Error ? err.message : String(err)));
  }
  const text = decoder.decode(new Uint8Array(memory.buffer, exports.result_ptr(), exports.result_len()));
  if (code !== 0) {
    throw new Error(text || "WASM execution failed");
  }
  return JSON.parse(text);
}

onmessage = async ({ data }) => {
  if (data.type === "init") {
    try {
      await getModule(data.wasmUrl);
      postMessage({ type: "ready" });
    } catch (err) {
      postMessage({ type: "init-error", error: err instanceof Error ? err.message : String(err) });
    }
    return;
  }

  try {
    const imgBytes = new Uint8Array(data.image);
    const fn = data.op === "palettes" ? "suggest_palettes" : "vectorize_json";
    const result = await execWasm(fn, imgBytes, data.payload, data.wasmUrl);
    postMessage({ id: data.id, op: data.op, result });
  } catch (err) {
    postMessage({ id: data.id, op: data.op, error: err instanceof Error ? err.message : String(err) });
  }
};
