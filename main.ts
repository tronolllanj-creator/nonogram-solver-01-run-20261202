import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

function parsePuzzle(content) {
    const lines = content.split(/\r?\n/);
    let lineIdx = 0;
    while (lineIdx < lines.length && lines[lineIdx].trim() === '') {
        lineIdx++;
    }
    if (lineIdx >= lines.length) return null;
    
    const parts = lines[lineIdx++].trim().split(/\s+/);
    const width = parseInt(parts[0], 10);
    const height = parseInt(parts[1], 10);
    
    const rows = [];
    for (let i = 0; i < height; i++) {
        while (lineIdx < lines.length && lines[lineIdx].trim() === '') {
            lineIdx++;
        }
        const line = lineIdx < lines.length ? lines[lineIdx++].trim() : '';
        if (line === '' || line === '0') {
            rows.push([]);
        } else {
            rows.push(line.split(/\s+/).map(Number));
        }
    }
    
    const cols = [];
    for (let j = 0; j < width; j++) {
        while (lineIdx < lines.length && lines[lineIdx].trim() === '') {
            lineIdx++;
        }
        const line = lineIdx < lines.length ? lines[lineIdx++].trim() : '';
        if (line === '' || line === '0') {
            cols.push([]);
        } else {
            cols.push(line.split(/\s+/).map(Number));
        }
    }
    
    return { width, height, rows, cols };
}

// Scratch state for line solver
let maxN = 0;
let maxK = 0;
let pref = null;
let suff = null;
let emptyPref = null;
let diff = null;

function ensureScratch(n, k) {
    const W = k + 1;
    const needed = (n + 1) * W;
    if (!pref || pref.length < needed || maxK < k || maxN < n) {
        maxN = Math.max(maxN, n);
        maxK = Math.max(maxK, k);
        const newW = maxK + 1;
        const size = (maxN + 1) * newW;
        pref = new Uint8Array(size);
        suff = new Uint8Array(size);
        emptyPref = new Int32Array(maxN + 1);
        diff = new Int32Array(maxN + 2);
    }
}

function solveLine(cells, clues) {
    const n = cells.length;
    const k = clues.length;
    ensureScratch(n, k);
    const W = k + 1;

    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
        emptyPref[i + 1] = emptyPref[i] + (cells[i] === 2 ? 1 : 0);
    }

    const pSize = (n + 1) * W;
    pref.fill(0, 0, pSize);
    suff.fill(0, 0, pSize);
    diff.fill(0, 0, n + 2);

    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
        pref[i * W] = (pref[(i - 1) * W] !== 0 && cells[i - 1] !== 1) ? 1 : 0;
    }

    for (let j = 1; j <= k; j++) {
        const L = clues[j - 1];
        for (let i = 1; i <= n; i++) {
            let ok = 0;
            if (pref[(i - 1) * W + j] !== 0 && cells[i - 1] !== 1) {
                ok = 1;
            } else {
                const s = i - L;
                if (s >= 0) {
                    const emptyCount = emptyPref[i] - emptyPref[s];
                    if (emptyCount === 0) {
                        const prevOk = (s === 0) ? pref[j - 1] : (cells[s - 1] !== 1 && pref[(s - 1) * W + (j - 1)] !== 0);
                        if (prevOk) {
                            ok = 1;
                        }
                    }
                }
            }
            pref[i * W + j] = ok;
        }
    }

    if (pref[n * W + k] === 0) {
        return 'contradiction';
    }

    suff[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
        suff[i * W + k] = (suff[(i + 1) * W + k] !== 0 && cells[i] !== 1) ? 1 : 0;
    }

    for (let j = k - 1; j >= 0; j--) {
        const L = clues[j];
        for (let i = n - 1; i >= 0; i--) {
            let ok = 0;
            if (suff[(i + 1) * W + j] !== 0 && cells[i] !== 1) {
                ok = 1;
            } else {
                const e = i + L;
                if (e <= n) {
                    const emptyCount = emptyPref[e] - emptyPref[i];
                    if (emptyCount === 0) {
                        const nextOk = (e === n) ? suff[n * W + (j + 1)] : (cells[e] !== 1 && suff[(e + 1) * W + (j + 1)] !== 0);
                        if (nextOk) {
                            ok = 1;
                        }
                    }
                }
            }
            suff[i * W + j] = ok;
        }
    }

    for (let j = 0; j < k; j++) {
        const L = clues[j];
        for (let s = 0; s <= n - L; s++) {
            const e = s + L;
            if ((emptyPref[e] - emptyPref[s]) === 0) {
                const leftOk = (s === 0) ? pref[j] : (cells[s - 1] !== 1 && pref[(s - 1) * W + j] !== 0);
                if (leftOk) {
                    const rightOk = (e === n) ? suff[n * W + (j + 1)] : (cells[e] !== 1 && suff[(e + 1) * W + (j + 1)] !== 0);
                    if (rightOk) {
                        diff[s]++;
                        diff[e]--;
                    }
                }
            }
        }
    }

    let run = 0;
    let solved = true;
    for (let p = 0; p < n; p++) {
        run += diff[p];
        const canFill = run > 0;
        let canEmpty = false;
        for (let j = 0; j <= k; j++) {
            if (pref[p * W + j] !== 0 && suff[(p + 1) * W + j] !== 0) {
                canEmpty = true;
                break;
            }
        }

        const val = cells[p];
        if (val === 0) {
            if (!canFill && !canEmpty) return 'contradiction';
            if (canFill && !canEmpty) {
                cells[p] = 1;
            } else if (!canFill && canEmpty) {
                cells[p] = 2;
            } else {
                solved = false;
            }
        } else if (val === 1) {
            if (!canFill) return 'contradiction';
        } else if (val === 2) {
            if (!canEmpty) return 'contradiction';
        }
    }

    if (!solved) {
        for (let p = 0; p < n; p++) {
            if (cells[p] === 0) {
                solved = false;
                break;
            }
        }
    }

    return solved ? 'solved' : 'ok';
}

function lineCells(grid, isRow, i, buf, W, H) {
    if (isRow) {
        for (let c = 0; c < W; c++) {
            buf[c] = grid[i * W + c];
        }
        return buf.subarray(0, W);
    } else {
        for (let r = 0; r < H; r++) {
            buf[r] = grid[r * W + i];
        }
        return buf.subarray(0, H);
    }
}

function writeLine(grid, isRow, i, cells, W, H, changedPositions) {
    let count = 0;
    if (isRow) {
        for (let c = 0; c < W; c++) {
            const idx = i * W + c;
            if (grid[idx] !== cells[c]) {
                grid[idx] = cells[c];
                changedPositions[count++] = c;
            }
        }
    } else {
        for (let r = 0; r < H; r++) {
            const idx = r * W + i;
            if (grid[idx] !== cells[r]) {
                grid[idx] = cells[r];
                changedPositions[count++] = r;
            }
        }
    }
    return changedPositions.subarray(0, count);
}

function propagate(puzzle, grid, seed = null, maxSolves = Infinity) {
    const H = puzzle.height;
    const W = puzzle.width;
    const numLines = H + W;
    const queue = [];
    const inQueue = new Uint8Array(numLines);
    let qHead = 0;

    if (seed === null) {
        for (let i = 0; i < numLines; i++) {
            queue.push(i);
            inQueue[i] = 1;
        }
    } else {
        for (let i = 0; i < seed.length; i++) {
            const id = seed[i];
            if (inQueue[id] === 0) {
                inQueue[id] = 1;
                queue.push(id);
            }
        }
    }

    const maxLen = Math.max(W, H);
    const buf = new Int8Array(maxLen);
    const changedPos = new Int32Array(maxLen);
    let solves = 0;

    while (qHead < queue.length) {
        const id = queue[qHead++];
        inQueue[id] = 0;
        solves++;
        if (solves > maxSolves) return 'capped';

        const isRow = id < H;
        const lineIdx = isRow ? id : id - H;
        const len = isRow ? W : H;
        const clues = isRow ? puzzle.rows[lineIdx] : puzzle.cols[lineIdx];

        const lineData = lineCells(grid, isRow, lineIdx, buf, W, H);
        const status = solveLine(lineData, clues);

        if (status === 'contradiction') {
            return 'contradiction';
        }

        const changed = writeLine(grid, isRow, lineIdx, lineData, W, H, changedPos);
        if (changed.length > 0) {
            if (isRow) {
                for (let k = 0; k < changed.length; k++) {
                    const c = changed[k];
                    const colLineId = H + c;
                    if (inQueue[colLineId] === 0) {
                        inQueue[colLineId] = 1;
                        queue.push(colLineId);
                    }
                }
            } else {
                for (let k = 0; k < changed.length; k++) {
                    const r = changed[k];
                    const rowLineId = r;
                    if (inQueue[rowLineId] === 0) {
                        inQueue[rowLineId] = 1;
                        queue.push(rowLineId);
                    }
                }
            }
        }
    }

    for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0) return 'ok';
    }
    return 'solved';
}

const NEG = -1e100;

function logaddexp(a, b) {
    if (a === NEG) return b;
    if (b === NEG) return a;
    if (a < b) {
        const t = a; a = b; b = t;
    }
    if (b - a < -50) return a;
    return a + Math.log1p(Math.exp(b - a));
}

function lineWeightedMarginals(cells, clues, lam) {
    const n = cells.length;
    const k = clues.length;
    const W = k + 1;

    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) {
        emptyPref[i + 1] = emptyPref[i] + (cells[i] === 2 ? 1 : 0);
    }

    const lamPref = new Float64Array(n + 1);
    lamPref[0] = 0;
    for (let i = 0; i < n; i++) {
        lamPref[i + 1] = lamPref[i] + clamp(lam[i], -15, 15);
    }

    const size = (n + 1) * W;
    const fwd = new Float64Array(size);
    fwd.fill(NEG);
    const bwd = new Float64Array(size);
    bwd.fill(NEG);

    fwd[0] = 0;
    for (let i = 1; i <= n; i++) {
        fwd[i * W] = cells[i - 1] !== 1 ? fwd[(i - 1) * W] : NEG;
    }

    for (let j = 1; j <= k; j++) {
        const L = clues[j - 1];
        for (let i = 1; i <= n; i++) {
            let v = NEG;
            if (cells[i - 1] !== 1) {
                v = logaddexp(v, fwd[(i - 1) * W + j]);
            }
            const s = i - L;
            if (s >= 0 && (emptyPref[i] - emptyPref[s]) === 0 && cells[i - 1] !== 1) {
                const prev = (s === 0) ? fwd[j - 1] : (cells[s - 1] !== 1 && cells[s - 1] !== 2 ? fwd[(s - 1) * W + (j - 1)] : NEG);
                if (prev !== NEG) {
                    v = logaddexp(v, prev + (lamPref[i] - lamPref[s]));
                }
            }
            fwd[i * W + j] = v;
        }
    }

    bwd[n * W + k] = 0;
    for (let i = n - 1; i >= 0; i--) {
        bwd[i * W + k] = cells[i] !== 1 ? bwd[(i + 1) * W + k] : NEG;
    }

    for (let j = k - 1; j >= 0; j--) {
        const L = clues[j];
        for (let i = n - 1; i >= 0; i--) {
            let v = NEG;
            if (cells[i] !== 1) {
                v = logaddexp(v, bwd[(i + 1) * W + j]);
            }
            const e = i + L;
            if (e <= n && (emptyPref[e] - emptyPref[i]) === 0 && cells[i] !== 1) {
                const next = (e === n) ? bwd[n * W + (j + 1)] : (cells[e] !== 1 && cells[e] !== 2 ? bwd[(e + 1) * W + (j + 1)] : NEG);
                if (next !== NEG) {
                    v = logaddexp(v, next + (lamPref[e] - lamPref[i]));
                }
            }
            bwd[i * W + j] = v;
        }
    }

    const total = fwd[n * W + k];
    if (total === NEG) return null;

    const logP = new Float64Array(n);
    logP.fill(NEG);

    for (let j = 0; j < k; j++) {
        const L = clues[j];
        for (let s = 0; s <= n - L; s++) {
            const e = s + L;
            if ((emptyPref[e] - emptyPref[s]) !== 0) continue;
            const left = (s === 0) ? fwd[j] : (cells[s - 1] === 1 || cells[s - 1] === 2 ? NEG : fwd[(s - 1) * W + j]);
            if (left === NEG) continue;
            const right = (e === n) ? bwd[n * W + (j + 1)] : (cells[e] === 1 || cells[e] === 2 ? NEG : bwd[(e + 1) * W + (j + 1)]);
            if (right === NEG) continue;

            const w = left + (lamPref[e] - lamPref[s]) + right;
            for (let p = s; p < e; p++) {
                logP[p] = logaddexp(logP[p], w);
            }
        }
    }

    const P = new Float64Array(n);
    for (let p = 0; p < n; p++) {
        P[p] = logP[p] === NEG ? 0 : Math.exp(logP[p] - total);
    }
    return P;
}

function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

function logit(p) {
    const cp = clamp(p, 1e-9, 1 - 1e-9);
    return Math.log(cp / (1 - cp));
}

function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

function runBP(puzzle, grid, opts) {
    const H = puzzle.height;
    const W = puzzle.width;
    const maxIter = opts.maxIter;
    const damp = opts.damp;
    const initR = opts.initR;
    const initC = opts.initC;

    let R = initR ? Float64Array.from(initR) : new Float64Array(W * H);
    let C = initC ? Float64Array.from(initC) : new Float64Array(W * H);

    const rowCells = new Int8Array(W);
    const colCells = new Int8Array(H);
    const lamR = new Float64Array(W);
    const lamC = new Float64Array(H);

    for (let it = 0; it < maxIter; it++) {
        let maxDelta = 0;

        for (let r = 0; r < H; r++) {
            for (let c = 0; c < W; c++) {
                rowCells[c] = grid[r * W + c];
                lamR[c] = C[r * W + c];
            }
            const Pline = lineWeightedMarginals(rowCells, puzzle.rows[r], lamR);
            if (Pline === null) return { P: null, R, C };
            for (let c = 0; c < W; c++) {
                const idx = r * W + c;
                const nv = clamp(logit(Pline[c]) - C[idx], -30, 30);
                const diff = Math.abs(nv - R[idx]);
                if (diff > maxDelta) maxDelta = diff;
                R[idx] = (1 - damp) * R[idx] + damp * nv;
            }
        }

        for (let c = 0; c < W; c++) {
            for (let r = 0; r < H; r++) {
                colCells[r] = grid[r * W + c];
                lamC[r] = R[r * W + c];
            }
            const Pline = lineWeightedMarginals(colCells, puzzle.cols[c], lamC);
            if (Pline === null) return { P: null, R, C };
            for (let r = 0; r < H; r++) {
                const idx = r * W + c;
                const nv = clamp(logit(Pline[r]) - R[idx], -30, 30);
                const diff = Math.abs(nv - C[idx]);
                if (diff > maxDelta) maxDelta = diff;
                C[idx] = (1 - damp) * C[idx] + damp * nv;
            }
        }

        if (maxDelta < 1e-3) break;
    }

    const P = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
        if (grid[i] === 1) P[i] = 1;
        else if (grid[i] === 2) P[i] = 0;
        else P[i] = sigmoid(R[i] + C[i]);
    }

    return { P, R, C };
}

function bpGuidedDFS(puzzle, grid, P, nodeBudget) {
    const H = puzzle.height;
    const W = puzzle.width;
    const cands = [];
    for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0) {
            cands.push(i);
        }
    }
    cands.sort((a, b) => {
        const diff = Math.abs(P[b] - 0.5) - Math.abs(P[a] - 0.5);
        if (diff !== 0) return diff;
        return a - b;
    });

    let nodes = 0;
    let budgetHit = false;

    function dfs(g, seed) {
        nodes++;
        if (nodes > nodeBudget) {
            budgetHit = true;
            return false;
        }
        const st = propagate(puzzle, g, seed);
        if (st === 'solved') return true;
        if (st === 'contradiction') return false;

        let nextIdx = -1;
        for (let i = 0; i < cands.length; i++) {
            const idx = cands[i];
            if (g[idx] === 0) {
                nextIdx = idx;
                break;
            }
        }
        if (nextIdx === -1) return false;

        const likely = P[nextIdx] >= 0.5 ? 1 : 2;
        const vals = [likely, 3 - likely];

        for (let i = 0; i < vals.length; i++) {
            const val = vals[i];
            const g2 = g.slice();
            g2[nextIdx] = val;
            const r = Math.floor(nextIdx / W);
            const c = nextIdx % W;
            if (dfs(g2, [r, H + c])) {
                g.set(g2);
                return true;
            }
            if (budgetHit) return false;
        }
        return false;
    }

    const solved = dfs(grid, null);
    return { solved, nodes, budgetHit };
}

function solvePuzzle(puzzle) {
    const W = puzzle.width;
    const H = puzzle.height;

    const ladder = [
        [200, 0.40],
        [100, 0.45],
        [50, 0.48]
    ];

    for (let l = 0; l < ladder.length; l++) {
        const K = ladder[l][0];
        const thresh = ladder[l][1];

        let grid = new Int8Array(W * H);
        let warmR = null;
        let warmC = null;
        let status = 'ok';

        let rounds = 0;
        while (rounds < 300) {
            rounds++;
            const st = propagate(puzzle, grid, null);
            if (st === 'solved') return { grid, solved: true };
            if (st === 'contradiction') {
                status = 'contradiction';
                break;
            }

            const bp = runBP(puzzle, grid, { maxIter: 6, damp: 0.5, initR: warmR, initC: warmC });
            if (bp.P === null) {
                status = 'contradiction';
                break;
            }
            warmR = bp.R;
            warmC = bp.C;
            const P = bp.P;

            const cands = [];
            for (let i = 0; i < grid.length; i++) {
                if (grid[i] === 0) cands.push(i);
            }
            cands.sort((a, b) => {
                const diff = Math.abs(P[b] - 0.5) - Math.abs(P[a] - 0.5);
                if (diff !== 0) return diff;
                return a - b;
            });

            let n = 0;
            for (let i = 0; i < cands.length; i++) {
                const idx = cands[i];
                if (n >= K) break;
                if (Math.abs(P[idx] - 0.5) < thresh) break;
                grid[idx] = P[idx] >= 0.5 ? 1 : 2;
                n++;
            }

            if (n === 0) {
                status = 'stuck';
                break;
            }
        }

        if (status === 'stuck') {
            const bp = runBP(puzzle, grid, { maxIter: 6, damp: 0.5, initR: warmR, initC: warmC });
            if (bp.P !== null) {
                const g2 = grid.slice();
                const stProp = propagate(puzzle, g2);
                if (stProp === 'solved') return { grid: g2, solved: true };
                if (stProp !== 'contradiction') {
                    const r = bpGuidedDFS(puzzle, g2, bp.P, 50000);
                    if (r.solved) return { grid: g2, solved: true };
                    if (!r.budgetHit) {
                        break;
                    }
                }
            }
        }
    }

    // PHASE 2
    const freshGrid = new Int8Array(W * H);
    const bp2 = runBP(puzzle, freshGrid, { maxIter: 200, damp: 0.5 });
    if (bp2.P !== null) {
        const stProp = propagate(puzzle, freshGrid);
        if (stProp === 'solved') return { grid: freshGrid, solved: true };
        if (stProp !== 'contradiction') {
            const r = bpGuidedDFS(puzzle, freshGrid, bp2.P, 500000);
            if (r.solved) return { grid: freshGrid, solved: true };
        }
    }

    return { grid: freshGrid, solved: false };
}

function main() {
    const ids = readdirSync(inputDir).sort();
    for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        const puzzlePath = join(inputDir, id, 'puzzle.txt');
        const solutionPath = join(outputDir, id, 'solution.txt');

        let content;
        try {
            content = readFileSync(puzzlePath, 'utf8');
        } catch (e) {
            continue;
        }

        const puzzle = parsePuzzle(content);
        if (!puzzle) continue;

        const { grid, solved } = solvePuzzle(puzzle);

        let linesOut = '';
        for (let r = 0; r < puzzle.height; r++) {
            let rowStr = '';
            for (let c = 0; c < puzzle.width; c++) {
                const val = grid[r * puzzle.width + c];
                rowStr += (val === 1 ? '#' : '.');
            }
            linesOut += rowStr + '\n';
        }

        mkdirSync(join(outputDir, id), { recursive: true });
        writeFileSync(solutionPath, linesOut, 'utf8');
    }
}

main();
// END main.ts