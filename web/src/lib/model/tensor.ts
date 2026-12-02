// Minimal dense linear algebra for the in-browser transformer.
//
// Global context: the model is tiny (d_model = 32, 24 positions), so plain row-major Float64Array
// matrices and naive loops are fast enough (< 1 ms per forward pass) and keep every intermediate value
// inspectable. Float64 is used so the TypeScript forward pass can be checked against TransformerLens's
// float64 caches to ~1e-9 (tests/unit/forward.test.ts).

/** Row-major matrix: element (r, c) lives at data[r * cols + c]. */
export interface Mat {
  rows: number;
  cols: number;
  data: Float64Array;
}

/** Allocate a rows x cols matrix (zero-filled unless data is given). */
export function mat(rows: number, cols: number, data?: ArrayLike<number>): Mat {
  const d = new Float64Array(rows * cols);
  if (data) d.set(data);
  return { rows, cols, data: d };
}

/** Read element (r, c). */
export function at(m: Mat, r: number, c: number): number {
  return m.data[r * m.cols + c];
}

/** Copy row r out as a plain number array (used by the UI to draw a vector strip). */
export function row(m: Mat, r: number): number[] {
  return Array.from(m.data.subarray(r * m.cols, (r + 1) * m.cols));
}

/** C = A @ B (naive triple loop; i-k-j order for cache-friendly access to B's rows). */
export function matmul(a: Mat, b: Mat): Mat {
  if (a.cols !== b.rows) throw new Error(`matmul shape mismatch ${a.rows}x${a.cols} @ ${b.rows}x${b.cols}`);
  const out = mat(a.rows, b.cols);
  for (let i = 0; i < a.rows; i++) {
    for (let k = 0; k < a.cols; k++) {
      const aik = a.data[i * a.cols + k];
      if (aik === 0) continue; // skip exact zeros (hand-crafted weights are sparse)
      const bOff = k * b.cols;
      const oOff = i * b.cols;
      for (let j = 0; j < b.cols; j++) out.data[oOff + j] += aik * b.data[bOff + j];
    }
  }
  return out;
}

/** Transpose. */
export function transpose(a: Mat): Mat {
  const out = mat(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) out.data[j * a.rows + i] = a.data[i * a.cols + j];
  return out;
}

/** Element-wise sum of any number of same-shape matrices. */
export function add(...ms: Mat[]): Mat {
  const out = mat(ms[0].rows, ms[0].cols);
  for (const m of ms) for (let i = 0; i < out.data.length; i++) out.data[i] += m.data[i];
  return out;
}

/** a - b element-wise. */
export function sub(a: Mat, b: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] - b.data[i];
  return out;
}

/** Multiply every element by s. */
export function scale(a: Mat, s: number): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] * s;
  return out;
}

/** Element-wise product. */
export function mul(a: Mat, b: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] * b.data[i];
  return out;
}

/** ReLU: max(0, x) element-wise (the MLP nonlinearity, act_fn = "relu"). */
export function relu(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] > 0 ? a.data[i] : 0;
  return out;
}

/** Gather rows by index: out[i] = a[idx[i]] (embedding lookup W_E[tokens]). */
export function gatherRows(a: Mat, idx: number[]): Mat {
  const out = mat(idx.length, a.cols);
  idx.forEach((r, i) => out.data.set(a.data.subarray(r * a.cols, (r + 1) * a.cols), i * a.cols));
  return out;
}

/** First n rows of a (positional embeddings W_pos[0..n-1]). */
export function headRows(a: Mat, n: number): Mat {
  return { rows: n, cols: a.cols, data: a.data.slice(0, n * a.cols) };
}

/** Row-wise numerically stable softmax; -Infinity entries (masked) get probability exactly 0. */
export function softmaxRows(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let mx = -Infinity;
    for (let j = 0; j < a.cols; j++) mx = Math.max(mx, a.data[i * a.cols + j]);
    let s = 0;
    for (let j = 0; j < a.cols; j++) {
      const v = a.data[i * a.cols + j];
      const e = v === -Infinity ? 0 : Math.exp(v - mx);
      out.data[i * a.cols + j] = e;
      s += e;
    }
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] /= s;
  }
  return out;
}

/** Row-wise log-softmax (log-probabilities of next tokens). */
export function logSoftmaxRows(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let mx = -Infinity;
    for (let j = 0; j < a.cols; j++) mx = Math.max(mx, a.data[i * a.cols + j]);
    let s = 0;
    for (let j = 0; j < a.cols; j++) s += Math.exp(a.data[i * a.cols + j] - mx);
    const lse = mx + Math.log(s);
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] = a.data[i * a.cols + j] - lse;
  }
  return out;
}

/** Frobenius norm sqrt(sum of squares) (used by composition scores). */
export function frob(a: Mat): number {
  let s = 0;
  for (const v of a.data) s += v * v;
  return Math.sqrt(s);
}

/** Largest absolute entry (used to scale colour maps). */
export function maxAbs(a: Mat | number[]): number {
  let m = 0;
  const d = "data" in a ? a.data : a;
  for (const v of d) if (Number.isFinite(v)) m = Math.max(m, Math.abs(v));
  return m;
}

/** Append one row to a matrix (KV-cache growth). */
export function appendRow(a: Mat, r: ArrayLike<number>): Mat {
  const out = mat(a.rows + 1, a.cols);
  out.data.set(a.data);
  out.data.set(r, a.rows * a.cols);
  return out;
}
