// Row-first nonogram solver — @climaxku (Climaxcuy).
// Konsep: exact line solver (DP maju/mundur) sampai fixed point, lalu DFS
// baris-pertama: susun baris satu demi satu, tiap penempatan baris dicek
// konsistensinya terhadap kolom (mask kolom dari line-solve terakhir);
// backtrack ke baris sebelumnya bila kolom mati. Ditulis dari nol di sesi
// ini; tanpa salinan kit/solver publik, tanpa acak, tanpa jam dinding —
// anggaran kerja memakai node budget deterministik, bukan wall clock.
//
// Varian A: baris atas->bawah, penempatan urutan generasi.
// Varian B: baris dengan penempatan konsisten tersedikit dulu, penempatan
//   diurutkan by skor mayoritas kolom (hitungan penempatan konsisten
//   tiap kolom: nilai yang paling sering muncul di kolomnya dicoba dulu).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const VARIANT = 'B';

// ---- anggaran kerja deterministik (work unit, bukan detik) ----
const PLACEMENT_CAP = 4000; // penempatan maks per baris sebelum fallback sel
const COUNT_CAP = 100000; // cap hitung penempatan (hindari overflow)
const BUDGET_SMALL = 4000000; // sisi <= 30
const BUDGET_MED = 8000000; // sisi 40..50
const BUDGET_LARGE = 20000000; // sisi 60..70

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

class Solver {
  p: Puzzle;
  work = 0;
  budget = 0;
  exhausted = false;
  // scratch DP (dipakai ulang, tanpa alokasi di jalur panas)
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Float64Array;
  cntB: Float64Array;
  vcF: Float64Array;
  vcE: Float64Array;
  canF: Uint8Array;
  canE: Uint8Array;
  preFill: Uint8Array;
  // kemungkinan terakhir per garis (dari line-solve terakhir garis itu):
  // rowCanF[r*W+c], colCanF[c*H+r] — 1 = sel itu bisa terisi di garis tsb.
  rowCanF: Uint8Array;
  rowCanE: Uint8Array;
  colCanF: Uint8Array;
  colCanE: Uint8Array;

  constructor(p: Puzzle) {
    this.p = p;
    const maxN = Math.max(p.width, p.height);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) maxK = Math.max(maxK, c.length);
    const sz = (maxN + 1) * (maxK + 1);
    this.fwd = new Uint8Array(sz);
    this.bwd = new Uint8Array(sz);
    this.cnt = new Float64Array(sz);
    this.cntB = new Float64Array(sz);
    this.vcF = new Float64Array(maxN);
    this.vcE = new Float64Array(maxN);
    this.canF = new Uint8Array(maxN);
    this.canE = new Uint8Array(maxN);
    this.preFill = new Uint8Array(maxN + 1);
    this.rowCanF = new Uint8Array(p.height * p.width).fill(1);
    this.rowCanE = new Uint8Array(p.height * p.width).fill(1);
    this.colCanF = new Uint8Array(p.width * p.height).fill(1);
    this.colCanE = new Uint8Array(p.width * p.height).fill(1);
  }

  // Snapshot/restore kemungkinan garis (state propagasi) untuk backtrack:
  // child DFS mengetatkan mask; saat kembali ke parent, mask parent
  // harus pulih apa adanya.
  snapPoss(): {
    rf: Uint8Array;
    re: Uint8Array;
    cf: Uint8Array;
    ce: Uint8Array;
  } {
    return {
      rf: this.rowCanF.slice(),
      re: this.rowCanE.slice(),
      cf: this.colCanF.slice(),
      ce: this.colCanE.slice(),
    };
  }

  restorePoss(s: {
    rf: Uint8Array;
    re: Uint8Array;
    cf: Uint8Array;
    ce: Uint8Array;
  }): void {
    this.rowCanF.set(s.rf);
    this.rowCanE.set(s.re);
    this.colCanF.set(s.cf);
    this.colCanE.set(s.ce);
  }

  // ---- exact line solver (DP maju/mundur) ----
  // cells: nilai -1/0/1 sepanjang n; clue: blok baris/kolom itu.
  // maskF/maskE: null (tanpa mask) atau Uint8Array n (1 = nilai diizinkan).
  // Mengisi canF/canE (this.canF/this.canE) dan mengembalikan:
  //   -1 kontradiksi, 0 ok tanpa sel paksa baru, 1 ok + ada sel paksa.
  // Sel paksa ditulis ke `forced` (Int8Array n, -1 = bukan paksa).
  solveLine(
    cells: Int8Array,
    n: number,
    clue: number[],
    maskF: Uint8Array | null,
    maskE: Uint8Array | null,
    forced: Int8Array,
  ): number {
    const k = clue.length;
    const W = k + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    this.work += n * W;
    // bisa-terisi / bisa-kosong per sel (dari nilai diketahui + mask)
    const canFillCell = (i: number): boolean =>
      cells[i] !== EMPTY && (maskF === null || maskF[i] === 1);
    const canEmptyCell = (i: number): boolean =>
      cells[i] !== FILLED && (maskE === null || maskE[i] === 1);
    // prefix sum "bisa terisi" untuk uji rentang blok O(1)
    const pre = this.preFill;
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (canFillCell(i) ? 1 : 0);
    const rangeFillable = (a: number, b: number): boolean =>
      pre[b] - pre[a] === b - a;

    fwd.fill(0, 0, (n + 1) * W);
    fwd[0] = 1;
    for (let i = 1; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (canEmptyCell(i - 1) && fwd[(i - 1) * W + j]) v = 1;
        if (j > 0) {
          const b = clue[j - 1];
          // blok j-1 berakhir di i-1 (sel i-b..i-1 terisi); sel i-b-1
          // harus kosong (kecuali i-b==0), blok-blok sebelumnya muat
          // di sel 0..i-b-2.
          if (i >= b && rangeFillable(i - b, i)) {
            if (i - b === 0) {
              if (fwd[j - 1]) v = 1;
            } else if (
              canEmptyCell(i - b - 1) &&
              fwd[(i - b - 1) * W + j - 1]
            ) {
              v = 1;
            }
          }
        }
        fwd[i * W + j] = v;
      }
    }
    if (!fwd[n * W + k]) return -1;

    bwd.fill(0, 0, (n + 1) * W);
    bwd[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (canEmptyCell(i) && bwd[(i + 1) * W + j]) v = 1;
        if (j < k) {
          const b = clue[j];
          if (i + b <= n && rangeFillable(i, i + b)) {
            if (i + b === n) {
              if (bwd[(i + b) * W + j + 1]) v = 1;
            } else if (
              canEmptyCell(i + b) &&
              bwd[(i + b + 1) * W + j + 1]
            ) {
              v = 1;
            }
          }
        }
        bwd[i * W + j] = v;
      }
    }
    if (!bwd[0]) return -1;

    const canF = this.canF;
    const canE = this.canE;
    canF.fill(0, 0, n);
    canE.fill(0, 0, n);
    for (let i = 0; i < n; i++) {
      if (canEmptyCell(i)) {
        for (let j = 0; j <= k; j++) {
          if (fwd[i * W + j] && bwd[(i + 1) * W + j]) {
            canE[i] = 1;
            break;
          }
        }
      }
      // sel terisi: ada blok j yang menutup i. Blok yang mulai di s butuh
      // sel s-1 kosong sebagai separator (fwd[s-1][j]: blok-blok sebelum
      // j muat di sel 0..s-2) — fwd[s][j] saja tidak cukup karena blok
      // j-1 bisa berakhir tepat di s-1 (terisi) dan menempel.
      outer: for (let j = 0; j < k; j++) {
        const b = clue[j];
        for (let s = Math.max(0, i - b + 1); s <= Math.min(i, n - b); s++) {
          const beforeOk =
            s === 0
              ? j === 0
              : canEmptyCell(s - 1) && fwd[(s - 1) * W + j] === 1;
          if (!beforeOk) continue;
          if (!rangeFillable(s, s + b)) continue;
          const after = s + b;
          if (after === n) {
            if (bwd[after * W + j + 1]) {
              canF[i] = 1;
              break outer;
            }
          } else if (
            canEmptyCell(after) &&
            bwd[(after + 1) * W + j + 1]
          ) {
            canF[i] = 1;
            break outer;
          }
        }
      }
    }

    let changed = 0;
    forced.fill(UNKNOWN, 0, n);
    for (let i = 0; i < n; i++) {
      const f = canF[i] === 1;
      const e = canE[i] === 1;
      if (!f && !e) return -1;
      if (cells[i] === FILLED && !f) return -1;
      if (cells[i] === EMPTY && !e) return -1;
      if (cells[i] === UNKNOWN) {
        if (f && !e) {
          forced[i] = FILLED;
          changed = 1;
        } else if (!f && e) {
          forced[i] = EMPTY;
          changed = 1;
        }
      }
    }
    return changed;
  }

  // ---- propagasi line-solve sampai fixed point (worklist) ----
  // Arc-consistency: tiap garis di-solve dengan mask dari garis tegak
  // lurusnya (kemungkinan terakhir garis itu); bila kemungkinan suatu
  // garis berubah, hanya garis tegak lurus yang bersangkutan yang
  // di-solve ulang. grid diubah di tempat. false = kontradiksi.
  // initRows/initCols: garis yang kotor di awal (null = semua garis).
  propagate(
    grid: Int8Array,
    initRows: boolean[] | null = null,
    initCols: boolean[] | null = null,
    arc = true,
  ): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    const rowCells = new Int8Array(W);
    const colCells = new Int8Array(H);
    const forced = new Int8Array(Math.max(W, H));
    const maskF = new Uint8Array(Math.max(W, H));
    const maskE = new Uint8Array(Math.max(W, H));
    const oldCanF = new Uint8Array(Math.max(W, H));
    const oldCanE = new Uint8Array(Math.max(W, H));
    // antrean garis: 0..H-1 baris, H..H+W-1 kolom
    const inQ = new Uint8Array(H + W);
    const stack: number[] = [];
    const push = (id: number) => {
      if (!inQ[id]) {
        inQ[id] = 1;
        stack.push(id);
      }
    };
    for (let r = 0; r < H; r++) if (initRows === null || initRows[r]) push(r);
    for (let c = 0; c < W; c++) if (initCols === null || initCols[c]) push(H + c);
    while (stack.length > 0) {
      const id = stack.pop() as number;
      inQ[id] = 0;
      if (id < H) {
        const r = id;
        for (let c = 0; c < W; c++) {
          rowCells[c] = grid[r * W + c];
          maskF[c] = arc ? this.colCanF[c * H + r] : 1;
          maskE[c] = arc ? this.colCanE[c * H + r] : 1;
        }
        oldCanF.set(this.rowCanF.subarray(r * W, r * W + W));
        oldCanE.set(this.rowCanE.subarray(r * W, r * W + W));
        const res = this.solveLine(rowCells, W, rows[r], maskF, maskE, forced);
        if (res < 0) return false;
        this.rowCanF.set(this.canF.subarray(0, W), r * W);
        this.rowCanE.set(this.canE.subarray(0, W), r * W);
        if (res === 1) {
          for (let c = 0; c < W; c++) {
            if (forced[c] !== UNKNOWN) {
              grid[r * W + c] = forced[c];
              push(H + c);
            }
          }
        }
        // kemungkinan baris berubah di kolom c -> mask kolom c berubah
        // (hanya saat arc-consistency aktif; tanpa arc, kemungkinan
        // garis tidak dipakai sebagai mask sehingga tidak memicu apa pun)
        if (arc) {
          for (let c = 0; c < W; c++) {
            if (
              this.canF[c] !== oldCanF[c] ||
              this.canE[c] !== oldCanE[c]
            ) {
              push(H + c);
            }
          }
        }
      } else {
        const c = id - H;
        for (let r = 0; r < H; r++) {
          colCells[r] = grid[r * W + c];
          maskF[r] = arc ? this.rowCanF[r * W + c] : 1;
          maskE[r] = arc ? this.rowCanE[r * W + c] : 1;
        }
        oldCanF.set(this.colCanF.subarray(c * H, c * H + H));
        oldCanE.set(this.colCanE.subarray(c * H, c * H + H));
        const res = this.solveLine(colCells, H, cols[c], maskF, maskE, forced);
        if (res < 0) return false;
        this.colCanF.set(this.canF.subarray(0, H), c * H);
        this.colCanE.set(this.canE.subarray(0, H), c * H);
        if (res === 1) {
          for (let r = 0; r < H; r++) {
            if (forced[r] !== UNKNOWN) {
              grid[r * W + c] = forced[r];
              push(r);
            }
          }
        }
        if (arc) {
          for (let r = 0; r < H; r++) {
            if (
              this.canF[r] !== oldCanF[r] ||
              this.canE[r] !== oldCanE[r]
            ) {
              push(r);
            }
          }
        }
      }
      if (this.work > this.budget) {
        this.exhausted = true;
        return true; // berhenti propagasi; grid parsial tetap dipakai
      }
    }
    return true;
  }

  isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // ---- hitung penempatan baris (DP hitung, cap COUNT_CAP) ----
  countPlacements(
    rowCells: Int8Array,
    n: number,
    clue: number[],
    maskF: Uint8Array,
    maskE: Uint8Array,
  ): number {
    const k = clue.length;
    const Wd = k + 1;
    const cnt = this.cnt;
    cnt.fill(0, 0, (n + 1) * Wd);
    const canFillCell = (i: number): boolean =>
      rowCells[i] !== EMPTY && maskF[i] === 1;
    const canEmptyCell = (i: number): boolean =>
      rowCells[i] !== FILLED && maskE[i] === 1;
    const pre = this.preFill;
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (canFillCell(i) ? 1 : 0);
    const rangeFillable = (a: number, b: number): boolean =>
      pre[b] - pre[a] === b - a;
    const cap = COUNT_CAP + 1;
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (canEmptyCell(i - 1)) v += cnt[(i - 1) * Wd + j];
        if (j > 0) {
          const b = clue[j - 1];
          if (i >= b && rangeFillable(i - b, i)) {
            if (i - b === 0) {
              v += cnt[(i - b) * Wd + j - 1];
            } else if (canEmptyCell(i - b - 1)) {
              v += cnt[(i - b - 1) * Wd + j - 1];
            }
          }
        }
        cnt[i * Wd + j] = v >= cap ? cap : v;
      }
    }
    return cnt[n * Wd + k];
  }

  // ---- enumerasi semua penempatan baris (dipanggil hanya bila count <= cap) ----
  enumeratePlacements(
    rowCells: Int8Array,
    n: number,
    clue: number[],
    maskF: Uint8Array,
    maskE: Uint8Array,
  ): Int8Array[] {
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(n).fill(EMPTY);
    const canFillCell = (i: number): boolean =>
      rowCells[i] !== EMPTY && maskF[i] === 1;
    const canEmptyCell = (i: number): boolean =>
      rowCells[i] !== FILLED && maskE[i] === 1;
    // panjang minimum sisa blok j..k-1 (blok + separator)
    const minRem = new Array<number>(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) {
      minRem[j] = minRem[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    }
    const rec = (j: number, pos: number): void => {
      if (out.length > PLACEMENT_CAP) return;
      if (j === k) {
        for (let i = pos; i < n; i++) {
          if (!canEmptyCell(i)) return;
          cur[i] = EMPTY;
        }
        out.push(cur.slice());
        return;
      }
      const b = clue[j];
      for (let s = pos; s + minRem[j] <= n; s++) {
        // sel pos..s-1 kosong
        let ok = true;
        for (let i = pos; i < s; i++) {
          if (!canEmptyCell(i)) {
            ok = false;
            break;
          }
          cur[i] = EMPTY;
        }
        if (!ok) break; // sel kosong yang tak-izin memblokir semua s lebih besar
        for (let i = s; i < s + b; i++) {
          if (!canFillCell(i)) {
            ok = false;
            break;
          }
          cur[i] = FILLED;
        }
        if (!ok) continue;
        const after = s + b;
        if (after < n) {
          if (!canEmptyCell(after)) continue;
          cur[after] = EMPTY;
        }
        rec(j + 1, after + 1);
        if (out.length > PLACEMENT_CAP) return;
      }
    };
    rec(0, 0);
    return out;
  }

  // ---- hitung penempatan per nilai sel (heuristik urutan; ber-cap) ----
  // Mengisi this.vcF/vcE: jumlah penempatan konsisten garis ini yang
  // sel i-nya terisi / kosong (cap COUNT_CAP+1). Dipakai untuk menilai
  // penempatan baris: nilai yang mayoritas di kolomnya lebih mungkin benar.
  lineValueCounts(cells: Int8Array, n: number, clue: number[]): void {
    const k = clue.length;
    const Wd = k + 1;
    const fc = this.cnt;
    const bc = this.cntB;
    const cap = COUNT_CAP + 1;
    const mul = (a: number, b: number): number => {
      const v = a * b;
      return v >= cap ? cap : v;
    };
    this.work += n * Wd * 2;
    const canFillCell = (i: number): boolean => cells[i] !== EMPTY;
    const canEmptyCell = (i: number): boolean => cells[i] !== FILLED;
    const pre = this.preFill;
    pre[0] = 0;
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + (canFillCell(i) ? 1 : 0);
    const rangeFillable = (a: number, b: number): boolean =>
      pre[b] - pre[a] === b - a;
    fc.fill(0, 0, (n + 1) * Wd);
    fc[0] = 1;
    for (let i = 1; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (canEmptyCell(i - 1)) v += fc[(i - 1) * Wd + j];
        if (j > 0) {
          const b = clue[j - 1];
          if (i >= b && rangeFillable(i - b, i)) {
            if (i - b === 0) v += fc[j - 1];
            else if (canEmptyCell(i - b - 1)) v += fc[(i - b - 1) * Wd + j - 1];
          }
        }
        fc[i * Wd + j] = v >= cap ? cap : v;
      }
    }
    bc.fill(0, 0, (n + 1) * Wd);
    bc[n * Wd + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (canEmptyCell(i)) v += bc[(i + 1) * Wd + j];
        if (j < k) {
          const b = clue[j];
          if (i + b <= n && rangeFillable(i, i + b)) {
            if (i + b === n) v += bc[(i + b) * Wd + j + 1];
            else if (canEmptyCell(i + b)) v += bc[(i + b + 1) * Wd + j + 1];
          }
        }
        bc[i * Wd + j] = v >= cap ? cap : v;
      }
    }
    const vcF = this.vcF;
    const vcE = this.vcE;
    vcF.fill(0, 0, n);
    vcE.fill(0, 0, n);
    for (let i = 0; i < n; i++) {
      if (canEmptyCell(i)) {
        let s = 0;
        for (let j = 0; j <= k; j++) {
          s += mul(fc[i * Wd + j], bc[(i + 1) * Wd + j]);
          if (s >= cap) {
            s = cap;
            break;
          }
        }
        vcE[i] = s;
      }
      for (let j = 0; j < k; j++) {
        const b = clue[j];
        for (let s0 = Math.max(0, i - b + 1); s0 <= Math.min(i, n - b); s0++) {
          if (!rangeFillable(s0, s0 + b)) continue;
          const before =
            s0 === 0
              ? j === 0
                ? 1
                : 0
              : canEmptyCell(s0 - 1)
                ? fc[(s0 - 1) * Wd + j]
                : 0;
          if (before === 0) continue;
          const after = s0 + b;
          const afterOk =
            after === n
              ? bc[after * Wd + j + 1]
              : canEmptyCell(after)
                ? bc[(after + 1) * Wd + j + 1]
                : 0;
          if (afterOk === 0) continue;
          vcF[i] += mul(before, afterOk);
          if (vcF[i] >= cap) {
            vcF[i] = cap;
            break;
          }
        }
        if (vcF[i] >= cap) break;
      }
    }
  }

  // ---- pilih baris berikutnya ----
  chooseRow(grid: Int8Array): number {
    const { width: W, height: H, rows } = this.p;
    if (VARIANT === 'A') {
      for (let r = 0; r < H; r++) {
        let unsolved = false;
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] === UNKNOWN) {
            unsolved = true;
            break;
          }
        }
        if (unsolved) return r;
      }
      return -1;
    }
    // Varian B: baris dengan penempatan konsisten tersedikit
    let best = -1;
    let bestCount = Infinity;
    const rowCells = new Int8Array(W);
    const maskF = new Uint8Array(W);
    const maskE = new Uint8Array(W);
    for (let r = 0; r < H; r++) {
      let unsolved = false;
      for (let c = 0; c < W; c++) {
        rowCells[c] = grid[r * W + c];
        maskF[c] = this.colCanF[c * H + r];
        maskE[c] = this.colCanE[c * H + r];
        if (rowCells[c] === UNKNOWN) unsolved = true;
      }
      if (!unsolved) continue;
      const cnt = this.countPlacements(rowCells, W, rows[r], maskF, maskE);
      if (cnt < bestCount) {
        bestCount = cnt;
        best = r;
        if (cnt <= 1) break;
      }
    }
    return best;
  }

  // ---- DFS baris-pertama ----
  // dirtyRows/dirtyCols: garis yang berubah dari parent (null = semua).
  dfs(
    grid: Int8Array,
    dirtyRows: boolean[] | null = null,
    dirtyCols: boolean[] | null = null,
    arc = true,
  ): Int8Array | null {
    if (this.exhausted) return null;
    this.work += 500;
    if (!this.propagate(grid, dirtyRows, dirtyCols, arc)) return null;
    if (this.exhausted) return null;
    if (this.isSolved(grid)) return grid;
    const { width: W, height: H, rows } = this.p;
    const r = this.chooseRow(grid);
    if (r < 0) return grid;
    const rowCells = new Int8Array(W);
    const maskF = new Uint8Array(W);
    const maskE = new Uint8Array(W);
    for (let c = 0; c < W; c++) {
      rowCells[c] = grid[r * W + c];
      maskF[c] = this.colCanF[c * H + r];
      maskE[c] = this.colCanE[c * H + r];
    }
    const cnt = this.countPlacements(rowCells, W, rows[r], maskF, maskE);
    if (cnt === 0) return null;
    // snapshot kemungkinan parent: tiap child mengetatkannya, dan tiap
    // penempatan gagal harus kembali ke keadaan parent.
    const snap = this.snapPoss();
    if (cnt <= PLACEMENT_CAP) {
      const pls = this.enumeratePlacements(rowCells, W, rows[r], maskF, maskE);
      if (VARIANT === 'B') {
        // urutkan: isi dulu kolom dengan unknown tersedikit (paling mengikat)
        const colUnknown = new Array<number>(W).fill(0);
        for (let c = 0; c < W; c++) {
          let u = 0;
          for (let rr = 0; rr < H; rr++) if (grid[rr * W + c] === UNKNOWN) u++;
          colUnknown[c] = u;
        }
        const scored = pls.map((pl, idx) => {
          let s = 0;
          for (let c = 0; c < W; c++) {
            if (pl[c] === FILLED) s += 1 / (1 + colUnknown[c]);
          }
          return { pl, s, idx };
        });
        scored.sort((a, b) => b.s - a.s || a.idx - b.idx);
        for (let i = 0; i < pls.length; i++) pls[i] = scored[i].pl;
      }
      const dR: boolean[] = new Array<boolean>(H).fill(false);
      dR[r] = true;
      const dC: boolean[] = new Array<boolean>(W).fill(true);
      for (const pl of pls) {
        this.work += 200;
        if (this.work > this.budget) {
          this.exhausted = true;
          return null;
        }
        const child = grid.slice();
        for (let c = 0; c < W; c++) child[r * W + c] = pl[c];
        const res = this.dfs(child, dR, dC, false);
        if (res !== null) return res;
        if (this.exhausted) return null;
        this.restorePoss(snap);
      }
      return null;
    }
    // Fallback: penempatan terlalu banyak — branch pada satu sel di baris ini.
    // Pilih sel unknown yang kolomnya paling membatasi (opsi paling sedikit).
    let bestC = -1;
    let bestKey = Infinity;
    for (let c = 0; c < W; c++) {
      if (rowCells[c] !== UNKNOWN) continue;
      const opts =
        (maskF[c] === 1 ? 1 : 0) + (maskE[c] === 1 ? 1 : 0);
      const key = opts * 1000 + c;
      if (key < bestKey) {
        bestKey = key;
        bestC = c;
      }
    }
    if (bestC < 0) return null;
    const vals: number[] = [];
    if (maskF[bestC] === 1) vals.push(FILLED);
    if (maskE[bestC] === 1) vals.push(EMPTY);
    const dR: boolean[] = new Array<boolean>(H).fill(false);
    dR[r] = true;
    const dC: boolean[] = new Array<boolean>(W).fill(false);
    dC[bestC] = true;
    for (const v of vals) {
      this.work += 200;
      if (this.work > this.budget) {
        this.exhausted = true;
        return null;
      }
      const child = grid.slice();
      child[r * W + bestC] = v;
      const res = this.dfs(child, dR, dC, false);
      if (res !== null) return res;
      if (this.exhausted) return null;
      this.restorePoss(snap);
    }
    return null;
  }

  solve(): Int8Array {
    const { width: W, height: H } = this.p;
    const side = Math.max(W, H);
    this.budget =
      side <= 30 ? BUDGET_SMALL : side <= 50 ? BUDGET_MED : BUDGET_LARGE;
    const grid = new Int8Array(W * H).fill(UNKNOWN);
    if (!this.propagate(grid)) return grid;
    if (this.isSolved(grid)) return grid;
    const res = this.dfs(grid);
    if (res !== null) return res;
    return grid; // parsial: unknown -> '.' saat tulis
  }
}

function gridToText(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = '';
    for (let c = 0; c < w; c++) {
      s += grid[r * w + c] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const solver = new Solver(p);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToText(grid, p.width, p.height));
}
