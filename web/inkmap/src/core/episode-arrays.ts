// The simulator writes little-endian, C-order NumPy arrays in ZIP sidecars.
// Read only the named columns, including their row width; ignore other streams.
import { unzipSync } from "three/examples/jsm/libs/fflate.module.js";

const widths = { "<f8": 8, "<u4": 4, "<i4": 4, "<i2": 2, "<u2": 2 } as const;
type Dtype = keyof typeof widths;
export const MAX_COLUMN_BYTES = 64_000_000;

export function columns(bytes: ArrayBuffer, names: string[]) {
  const members = new Set(names.map(name => name + ".npy"));
  let total = 0;
  const entries = unzipSync(new Uint8Array(bytes), {
    filter: entry => {
      if (!members.has(entry.name)) return false;
      total += entry.originalSize;
      if (entry.originalSize > MAX_COLUMN_BYTES || total > MAX_COLUMN_BYTES)
        throw new Error(`Column ${entry.name} exceeds size limit.`);
      return true;
    },
  });
  return (key: string, dtype: Dtype, width = 1): number[] => {
    const data = entries[key + ".npy"];
    if (!data || data.length < 10 || data[0] !== 0x93 || String.fromCharCode(...data.slice(1, 6)) !== "NUMPY" || data[6] !== 1)
      throw new Error(`Missing or unsupported NumPy column ${key}.`);
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const offset = 10 + view.getUint16(8, true);
    const header = new TextDecoder().decode(data.subarray(10, offset));
    const shape = header.match(/'shape':\s*\((\d+),\s*(\d*)\s*\)/);
    if (!shape || !header.includes(`'descr': '${dtype}'`) || !header.includes("'fortran_order': False") ||
        (width === 1 ? shape[2] !== "" : Number(shape[2]) !== width) ||
        offset + Number(shape[1]) * width * widths[dtype] !== data.length)
      throw new Error(`Unexpected layout for ${key}.`);
    return Array.from({ length: Number(shape[1]) * width }, (_, i) => {
      const at = offset + widths[dtype] * i;
      switch (dtype) {
        case "<u4": return view.getUint32(at, true);
        case "<i4": return view.getInt32(at, true);
        case "<i2": return view.getInt16(at, true);
        case "<u2": return view.getUint16(at, true);
        case "<f8": return view.getFloat64(at, true);
      }
    });
  };
}
