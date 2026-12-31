// Checks the three light puzzles in Whisperwood Ruins, using the layout and rules in index.html.
// Run: node tools/test_ruin_puzzles.js
const s = require('fs').readFileSync(__dirname + '/../index.html', 'utf8');
const cut = (a, b) => { const i = s.indexOf(a), j = s.indexOf(b, i); if (i < 0 || j < 0) throw Error('not found: ' + a); return s.slice(i, j + b.length); };
const L = new Function(cut('/* LOG-PUZZLE-LOGIC:start', 'LOG-PUZZLE-LOGIC:end */') + 'return{logParse,logRoll,logStep}')();
const GW = 40, GH = 26;
const base = new Function('GW', 'GH', cut('const gm=Array.from', "gm[3][7]='C';") + 'return gm')(GW, GH);
const ROOMS = new Function(cut('const PZ_ROOMS=', 'solvedD:[3]}];') + 'return PZ_ROOMS')();
const R3 = L.logParse(new Function('return ' + s.match(/const R3=\(\(\)=>\{const p=logParse\((\[[^\]]*\])/)[1])());
const NOJUMP = process.argv.includes('--nojump');
const D = [[1, 0], [0, 1], [-1, 0], [0, -1]], START = { rr1: [18, 21], rr2: [18, 12], rr3: [9, 11] };
let bad = 0;
for (const R of ROOMS) {
  const logsOn = R.id === 'rr3';
  const grid = logs => {
    const g = base.map(r => r.slice());
    if (logsOn) for (let c = 0; c < R3.w * R3.h; c++) if (!R3.rock[c])
      g[4 + Math.floor(c / R3.w)][3 + c % R3.w] = logs.logs.some(l => l.cells.includes(c)) ? 'L' : R3.water[c] && !logs.filled.includes(c) ? '~' : '.';
    return g;
  };
  const trace = (g, from, d) => {
    const cells = []; let [x, z] = from;
    for (;;) { x += D[d][0]; z += D[d][1]; if (x < R.box[0] || x >= R.box[1] || z < R.box[2] || z >= R.box[3] || '#SFLC'.includes(g[z][x])) break; cells.push(x + ',' + z); }
    return { cells, end: x + ',' + z };
  };
  const key = q => q.x + ',' + q.z + '|' + q.d + '|' + (logsOn ? JSON.stringify(q.logs) + !!q.done : '');
  const first = { x: START[R.id][0], z: START[R.id][1], d: R.statues.map(t => t.d0), logs: R3.state, path: [] };
  const seen = new Map([[key(first), first]]), queue = [first], back = new Map();
  let solution = null;
  for (let i = 0; i < queue.length; i++) {
    const q = queue[i], g = grid(q.logs), lit = new Set(), rune = R.rune.join();
    if (!q.done) R.statues.forEach((t, n) => trace(g, t.c, q.d[n]).cells.forEach(c => c !== rune && lit.add(c)));
    const floor = (x, z) => g[z] && g[z][x] === '.' && !lit.has(x + ',' + z);
    const go = (change, what) => {
      const n = Object.assign({}, q, change, { path: what ? q.path.concat(what + ' from ' + [q.x - R.box[0] + 1, q.z - R.box[2] + 1]) : q.path }), k = key(n);
      if (!back.has(k)) back.set(k, []); back.get(k).push(key(q));
      if (!seen.has(k)) { seen.set(k, n); queue.push(n); }
    };
    if (q.done && q.x === 7 && q.z === 4 && !solution) solution = q.path.concat('open the chest from the front');
    if (!q.done && q.x === R.rune[0] && q.z === R.rune[1] && q.d.some((d, n) => trace(g, R.statues[n].c, d).cells.includes(rune)))
      D.forEach((_, d) => { if (trace(g, R.rune, d).end !== R.crystal.join()) return;
        if (logsOn) go({ done: true }, 'shield ' + 'ESWN'[d]); else if (!solution) solution = q.path.concat('shield ' + 'ESWN'[d]); });
    D.forEach(([dx, dz], d) => {
      const ax = q.x + dx, az = q.z + dz, bx = ax + dx, bz = az + dz;
      if (floor(ax, az)) go({ x: ax, z: az });
      if (!(NOJUMP && logsOn) && (lit.has(ax + ',' + az) || g[az][ax] === '=') && floor(bx, bz)) go({ x: bx, z: bz }, 'jump ' + 'ESWN'[d]);
      R.statues.forEach((t, n) => { const nd = q.d.map((v, m) => m === n ? (v + 1) % 4 : v), hurts = logsOn && trace(g, t.c, nd[n]).cells.includes(q.x + ',' + q.z); // Room 3: Pip never has to stand in the beam
        if (!q.done && !hurts && t.c[0] === ax && t.c[1] === az) go({ d: q.d.map((v, m) => m === n ? (v + 1) % 4 : v) }, 'turn statue ' + (n + 1)); });
      if (logsOn && g[az][ax] === 'L') {
        const at = (q.z - 4) * R3.w + q.x - 3, n = q.logs.logs.findIndex(l => l.cells.includes(L.logStep(R3, at, dx, dz)));
        const r = n >= 0 && L.logRoll(R3, q.logs, n, dx, dz, at);
        if (r) go({ logs: r.state }, 'roll ' + q.logs.logs[n].id + ' ' + 'ESWN'[d]);
      }
    });
  }
  // Room 3 also needs the chest's front reached after the crystal wakes; a log left there bars it until the lever restarts the room
  // no dead ends: from every position it must still be possible to get back to the reset lever
  const ok = new Set([...seen].filter(([, q]) => q.x === R.lever[0] && q.z === R.lever[1]).map(([k]) => k)), todo = [...ok];
  for (const k of todo) for (const p of back.get(k) || []) if (!ok.has(p)) { ok.add(p); todo.push(p); }
  console.log(R.id, solution ? 'solvable:' : 'NOT SOLVABLE', solution ? solution.join(' | ') : '');
  for (const [k, q] of seen) if (!ok.has(k)) { console.log('  e.g. stuck after:', q.path.join(' | '), 'at', q.x - R.box[0] + 1, q.z - R.box[2] + 1); break; }
  console.log('  positions:', seen.size, ' cannot get back to the lever from:', seen.size - ok.size);
  if (!solution) bad++;
}
process.exit(bad ? 1 : 0);
